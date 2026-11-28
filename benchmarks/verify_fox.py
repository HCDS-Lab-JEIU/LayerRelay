"""Render and compare the three full T5 encoder benchmark outputs."""
import copy
import gc
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .benchmark_ltx import (
    ROOT, TIMES, BlockStack, Checkpoint, StreamingModel, pipeline,
    profile, torch, nn, transformer, write_layer, AutoencoderKLLTXVideo, cpu_offload,
)
from diffusers.loaders.single_file_utils import convert_ltx_vae_checkpoint_to_diffusers
from diffusers.utils import export_to_video


def write_preview(directory):
    import imageio.v2 as imageio

    with imageio.get_reader(directory / "fox.mp4") as reader:
        frames = [Image.fromarray(frame) for index, frame in enumerate(reader) if index % 3 == 0]
    frames[0].save(directory / "preview.gif", save_all=True, append_images=frames[1:],
                   duration=[120, 130] * (len(frames) // 2) + [120] * (len(frames) % 2), loop=0)


def load_vae():
    ck = Checkpoint()
    with ck.path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    ck.entries = {key: value for key, value in header.items() if key.startswith("vae.")}
    with torch.device("meta"):
        vae = AutoencoderKLLTXVideo(
            block_out_channels=(128, 256, 512, 1024, 2048), down_block_types=("LTXVideo095DownBlock3D",) * 4,
            decoder_block_out_channels=(256, 512, 1024), layers_per_block=(4, 6, 6, 2, 2),
            decoder_layers_per_block=(5, 5, 5, 5), spatio_temporal_scaling=(True,) * 4,
            decoder_spatio_temporal_scaling=(True,) * 3, decoder_inject_noise=(False,) * 4,
            downsample_type=("spatial", "temporal", "spatiotemporal", "spatiotemporal"),
            upsample_residual=(True,) * 3, upsample_factor=(2,) * 3, timestep_conditioning=True,
            spatial_compression_ratio=32, temporal_compression_ratio=8)
    vae.load_state_dict(convert_ltx_vae_checkpoint_to_diffusers(ck.state(ck.entries)), assign=True)
    vae.eval()
    cpu_offload(vae, execution_device=torch.device("cuda:0"))
    vae.enable_tiling(tile_sample_min_height=192, tile_sample_min_width=192, tile_sample_min_num_frames=16,
                      tile_sample_stride_height=128, tile_sample_stride_width=128, tile_sample_stride_num_frames=8)
    vae.use_framewise_decoding=True
    return vae


@torch.inference_mode()
def render(model, sample, budget, blocks, paths, calls):
    runner = StreamingModel(nn.Identity(), nn.Identity(), blocks, paths, budget,
                            reuse_counts=[n - 1 for n in calls])
    model.transformer_blocks = nn.ModuleList([BlockStack(runner)])
    try:
        pipe = pipeline(model, "cuda")
        emb = sample["last_hidden_state"].cuda()
        rng = torch.Generator().manual_seed(42)
        latent = pipe(prompt_embeds=emb, prompt_attention_mask=torch.ones_like(emb[:, :, 0], dtype=torch.long),
                      height=256, width=384, num_frames=65, frame_rate=24, guidance_scale=1.0,
                      timesteps=list(TIMES), generator=rng, output_type="latent").frames
        return latent.cpu(), rng.get_state()
    finally:
        model.transformer_blocks = nn.ModuleList()


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cache = ROOT / ".cache"
    dest = ROOT / "docs/examples/fox"
    dest.mkdir(parents=True, exist_ok=True)
    budgets = (1, 2, 4)
    samples = [torch.load(cache / f"fox-{gb}GB.pt", weights_only=True) for gb in budgets]
    model = transformer()
    calls = profile(model, samples[0])
    ck = Checkpoint()
    blocks = model.transformer_blocks
    model.transformer_blocks = nn.ModuleList()
    model.load_state_dict(ck.state(model.state_dict()), assign=True)
    model.cuda()
    outputs = []
    report = {}
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        paths = []
        for i, block in enumerate(blocks):
            material = copy.deepcopy(block)
            ck.load_block(material, i)
            path = Path(directory) / f"{i}.weights"
            write_layer(path, material)
            paths.append(path)
            del material
        for gb, sample in zip(budgets, samples):
            print(f"Denoising with {gb} GB", flush=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            outputs.append(render(model, sample, gb * 10**9, blocks, paths, calls))
            report[f"{gb}GB"] = dict(denoise_seconds=perf_counter() - start,
                                     denoise_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    vae = load_vae()
    pipe = pipeline(transformer(), "cuda")
    for gb, (latent, state) in zip(budgets, outputs):
        print(f"Decoding {gb} GB result", flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        latent = pipe._denormalize_latents(latent.cuda(), vae.latents_mean, vae.latents_std,
                                           vae.config.scaling_factor).half()
        noise = torch.randn(latent.shape, generator=torch.Generator().set_state(state), dtype=latent.dtype).cuda()
        video = vae.decode(.975 * latent + .025 * noise, torch.tensor([.05], device="cuda", dtype=latent.dtype),
                           return_dict=False)[0]
        frames = pipe.video_processor.postprocess_video(video, output_type="np")[0]
        decode_seconds = perf_counter() - start
        if frames.shape != (65, 256, 384, 3) or not np.isfinite(frames).all():
            raise ValueError("Invalid video")
        pixels = np.rint(frames * 255).astype(np.uint8)
        if gb == 1:
            reference = pixels.copy()
            export_to_video([Image.fromarray(frame) for frame in pixels], str(dest / "fox.mp4"), fps=24)
            Image.fromarray(np.concatenate(pixels[[0, 21, 43, 64]], axis=1)).save(dest / "frames.jpg", quality=92)
        report[f"{gb}GB"].update(rgb8_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                                 unequal_values=int(np.count_nonzero(reference != pixels)),
                                 decode_seconds=decode_seconds,
                                 decode_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    (dest / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)
    if any(row["unequal_values"] for row in report.values()):
        raise ValueError("Decoded RGB pixels differed between pool budgets")
    write_preview(dest)


if __name__ == "__main__":
    main()
