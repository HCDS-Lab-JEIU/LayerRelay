"""Compare pretrained image models with resident CUDA and disk-streamed weights."""
import argparse
import json
from pathlib import Path
import tempfile

import torch
from torch import nn

from layerrelay import StreamingModel, write_layer


def stream_blocks(stem, head, blocks, directory, pool_mib, *, pool_policy="packed", host_budget=None):
    paths = []
    for i, block in enumerate(blocks):
        path = Path(directory) / f"{i}.weights"
        write_layer(path, block)
        block.to("meta")
        paths.append(path)
    return StreamingModel(stem, head, blocks, paths, pool_mib * 2**20,
                          pool_policy=pool_policy, host_budget=host_budget)


class Stem(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, image):
        x = self.conv(image)
        return x, (x,)


class Stage(nn.Module):
    def __init__(self, block, kind):
        super().__init__()
        self.block = block
        self.kind = kind

    def forward(self, state, temb):
        x, skips = state
        if self.kind == "down":
            x, extra = self.block(x, temb)
            return x, skips + extra
        if self.kind == "mid":
            return self.block(x, temb), skips
        count = len(self.block.resnets)
        return self.block(x, skips[-count:], temb), skips[:-count]


class FinalImage(nn.Sequential):
    def forward(self, state):
        x, skips = state
        assert not skips
        return super().forward(x)


def load_ddpm(folder):
    from diffusers import UNet2DModel
    from safetensors.torch import load_file

    model = UNet2DModel.from_config(UNet2DModel.load_config(folder))
    state = load_file(folder / "diffusion_pytorch_model.safetensors")
    # The original Diffusers checkpoint predates the current attention names.
    names = {"query": "to_q", "key": "to_k", "value": "to_v", "proj_attn": "to_out.0"}
    model.load_state_dict({".".join(names.get(s, s) for s in k.split(".")): v
                           for k, v in state.items()})
    del state
    return model.eval()


def generate_ddpm(predict, scheduler, steps=50, seed=42):
    scheduler.set_timesteps(steps)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((1, 3, 32, 32), device="cuda", generator=rng)
    trajectory = []
    for t in scheduler.timesteps:
        noise = predict(x, t.to("cuda"))
        x = scheduler.step(noise, t, x, generator=rng).prev_sample
        trajectory.append(x.cpu())
    return torch.stack(trajectory)


def stream_ddpm(model, directory, pool_mib):
    blocks = [Stage(b, "down") for b in model.down_blocks]
    blocks.append(Stage(model.mid_block, "mid"))
    blocks.extend(Stage(b, "up") for b in model.up_blocks)
    head = FinalImage(model.conv_norm_out, model.conv_act, model.conv_out)
    runner = stream_blocks(Stem(model.conv_in), head, blocks, directory, pool_mib)
    model.time_embedding.cuda()

    def predict(x, t):
        emb = model.time_embedding(model.time_proj(t.expand(x.shape[0])))
        return runner(x, temb=emb)

    return runner, predict


def ddpm(folder, directory):
    from diffusers import DDPMScheduler
    model = load_ddpm(folder).cuda()
    scheduler = DDPMScheduler.from_pretrained(folder, local_files_only=True)
    reference = generate_ddpm(lambda x, t: model(x, t).sample, scheduler)
    runner, predict = stream_ddpm(model.cpu(), directory, 64)
    return runner, generate_ddpm(predict, scheduler), reference


def dinov2(folder, directory):
    from transformers import Dinov2Model
    model, info = Dinov2Model.from_pretrained(folder, local_files_only=True,
                                               output_loading_info=True, attn_implementation="eager")
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete DINOv2 checkpoint: {info}")
    model.eval().cuda()
    pixels = torch.randn((1, 3, 224, 224), generator=torch.Generator().manual_seed(42)).cuda()
    reference = model(pixels).last_hidden_state.cpu()
    model.cpu()
    runner = stream_blocks(model.embeddings, model.layernorm, list(model.encoder.layer), directory, 128)
    return runner, runner(pixels).cpu(), reference


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("ddpm", "dinov2"))
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as directory:
        run = ddpm if args.model == "ddpm" else dinov2
        runner, actual, reference = run(args.checkpoint, directory)
        assert torch.isfinite(reference).all() and reference.std() > 0
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
        print(json.dumps(dict(model=args.model, gpu=torch.cuda.get_device_name(),
                              compared_shape=list(actual.shape), dtype=str(actual.dtype),
                              blocks=len(runner.layers), slots=runner.plan.slots,
                              intermediate_mib=sum(n for _, n in runner.layouts) / 2**20,
                              pool_mib=runner.pool.numel() / 2**20,
                              max_abs_error=(actual-reference).abs().max().item())))


if __name__ == "__main__":
    main()
