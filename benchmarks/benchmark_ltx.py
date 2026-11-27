"""Profile and compare the real LTX-Video distilled denoising loop."""
import gc
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

from .benchmark_paths import ROOT, EMBEDDING, LTX
sys.path.insert(0, str(LTX / ".deps"))
sys.path.append(str(LTX.parent.parent / "shared-models/Wan/.deps"))

import torch
from torch import nn
from accelerate import cpu_offload
from diffusers import (AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler,
                       LTXConditionPipeline, LTXVideoTransformer3DModel)
from diffusers.loaders.single_file_utils import convert_ltx_transformer_checkpoint_to_diffusers

from layerrelay.streaming import StreamingModel, write_layer

MIB = 2**20
TIMES = [1000, 993.7, 987.5, 981.2, 975, 909.4, 725]


class Pipeline(LTXConditionPipeline):
    @property
    def _execution_device(self):
        return self.bench_device


class BlockStack(nn.Module):
    def __init__(self, runner):
        super().__init__()
        self.runner = runner

    def forward(self, hidden_states, **conditions):
        return self.runner(hidden_states, **conditions)


def transformer():
    with torch.device("meta"):
        return LTXVideoTransformer3DModel(
            num_attention_heads=32, attention_head_dim=64, cross_attention_dim=2048,
            num_layers=28, caption_channels=4096, qk_norm="rms_norm_across_heads",
            attention_bias=True, attention_out_bias=True).half().eval()


def pipeline(model, device):
    with torch.device("meta"):
        vae = AutoencoderKLLTXVideo(spatial_compression_ratio=32, temporal_compression_ratio=8).half()
    pipe = Pipeline(FlowMatchEulerDiscreteScheduler(), vae, None, None, model)
    pipe.bench_device = torch.device(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(pipe, sample, callback=None):
    prompt = sample["last_hidden_state"].to(pipe.bench_device)
    return pipe(prompt_embeds=prompt, prompt_attention_mask=torch.ones(
        prompt.shape[:2], dtype=torch.long, device=prompt.device),
        height=256, width=320, num_frames=65, frame_rate=24, guidance_scale=1.0,
        timesteps=list(TIMES), generator=torch.Generator().manual_seed(42),
        output_type="latent", callback_on_step_end=callback).frames


def profile(model, sample):
    # Run the concrete outer scheduler on CPU. Transformer kernels operate on
    # shape-only tensors, so profiling does not load the checkpoint.
    calls = [0] * len(model.transformer_blocks)
    def count(i):
        def visit(*_):
            calls[i] += 1
        return visit
    hooks = [block.register_forward_pre_hook(count(i)) for i, block in enumerate(model.transformer_blocks)]
    def to_meta(module, args, kwargs):
        return args, {k: v.to("meta") if torch.is_tensor(v) else v for k, v in kwargs.items()}
    def to_cpu(module, args, output):
        return (torch.zeros(output[0].shape, dtype=output[0].dtype),)
    hooks.extend((model.register_forward_pre_hook(to_meta, with_kwargs=True),
                  model.register_forward_hook(to_cpu)))
    try:
        generate(pipeline(model, "cpu"), sample)
    finally:
        for hook in hooks:
            hook.remove()
    return calls


class Checkpoint:
    def __init__(self):
        self.path = LTX / "models/ltxv-2b-0.9.8-distilled.safetensors"
        with self.path.open("rb") as f:
            hdr = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            self.base = f.tell()
        self.entries = convert_ltx_transformer_checkpoint_to_diffusers(
            {k: v for k, v in hdr.items() if k.startswith("model.diffusion_model.")})

    def state(self, keys):
        result = {}
        with self.path.open("rb") as f:
            for k in keys:
                entry = self.entries[k]
                dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[entry["dtype"]]
                t = torch.empty(entry["shape"], dtype=dtype)
                start, end = entry["data_offsets"]
                f.seek(self.base + start)
                if f.readinto(memoryview(t.reshape(-1).view(torch.uint8).numpy()).cast("B")) != end-start:
                    raise EOFError(k)
                result[k] = t.half()
        return result

    def load_block(self, block, i):
        prefix = f"transformer_blocks.{i}."
        state = self.state(prefix + k for k in block.state_dict())
        block.load_state_dict({k[len(prefix):]: v for k, v in state.items()}, assign=True)


def measure(model, sample, runner=None):
    pipe = pipeline(model, "cuda")
    rows = []
    start = 0
    def begin(*_):
        nonlocal start
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
    def end(pipe, i, t, kwargs):
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        latent = kwargs["latents"].cpu()
        if not torch.isfinite(latent).all():
            raise RuntimeError(f"Non-finite latents at step {i}")
        rows.append(dict(step=i+1, seconds=elapsed,
                         allocated_mib=torch.cuda.max_memory_allocated()/MIB,
                         reserved_mib=torch.cuda.max_memory_reserved()/MIB,
                         transfer_bytes=runner.last_transfer_bytes if runner else None,
                         hash=hashlib.sha256(latent.numpy().tobytes()).hexdigest()))
        return kwargs
    hook = model.register_forward_pre_hook(begin, prepend=True)
    try:
        generate(pipe, sample, end)
    finally:
        hook.remove()
    return rows


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(1024*MIB/torch.cuda.get_device_properties(0).total_memory)
    sample = torch.load(EMBEDDING, weights_only=True)
    model = transformer()
    calls = profile(model, sample)
    print("Observed block calls before loading weights:", calls, flush=True)
    checkpoint = Checkpoint()
    if set(model.state_dict()) != set(checkpoint.entries):
        raise ValueError("Unexpected LTX checkpoint layout")
    endpoints = checkpoint.state(k for k in model.state_dict() if not k.startswith("transformer_blocks."))
    blocks = model.transformer_blocks
    model.transformer_blocks = nn.ModuleList()
    model.load_state_dict(endpoints, assign=True)
    model.cuda()
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    report = dict(gpu=torch.cuda.get_device_name(), shape=[65,256,320], seed=42,
                  prompt=sample["prompt"], timesteps=TIMES, calls=calls, trials=[])
    output = cache / "ltx-denoising-comparison.json"
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        paths = []
        for i, block in enumerate(blocks):
            # Keep the real runner's templates on meta. Export FP16 once for both policies.
            material = copy.deepcopy(block)
            checkpoint.load_block(material, i)
            path = Path(directory) / f"{i}.weights"
            write_layer(path, material)
            paths.append(path)
            del material
        runner = StreamingModel(nn.Identity(), nn.Identity(), blocks, paths, 768*MIB,
                                reuse_counts=[max(0, n-1) for n in calls])
        model.transformer_blocks = nn.ModuleList([BlockStack(runner)])
        lo, hi = runner.plan.groups[runner.preferred]
        report.update(selected_blocks=list(range(lo, hi)), pool_bytes=runner.pool.numel())
        print("Retained blocks:", report["selected_blocks"], flush=True)
        for policy in ("reload", "retain", "retain", "reload"):
            runner.invalidate_weights()
            runner.retain_weights = policy == "retain"
            rows = measure(model, sample, runner)
            report["trials"].append(dict(policy=policy, steps=rows))
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(policy, [round(row["seconds"],3) for row in rows], flush=True)
        model.transformer_blocks = nn.ModuleList()
        del runner, model
    gc.collect()
    torch.cuda.empty_cache()
    # The project's original --stream-text-encoder generation path keeps
    # transformer weights in CPU RAM and uses Accelerate's submodule hooks.
    native = transformer()
    for i, block in enumerate(native.transformer_blocks):
        checkpoint.load_block(block, i)
    native.load_state_dict(endpoints, strict=False, assign=True)
    cpu_offload(native, execution_device=torch.device("cuda:0"))
    for _ in range(2):
        rows = measure(native, sample)
        report["trials"].append(dict(policy="cpu_offload", steps=rows))
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("cpu_offload", [round(row["seconds"],3) for row in rows], flush=True)
    reference = [r["hash"] for r in report["trials"][0]["steps"]]
    for trial in report["trials"]:
        assert [r["hash"] for r in trial["steps"]] == reference
    print("All latent hashes match", flush=True)


if __name__ == "__main__":
    main()
