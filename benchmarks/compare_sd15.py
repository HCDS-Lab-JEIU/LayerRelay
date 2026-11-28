"""Compare Stable Diffusion v1.5 FP32 on one GPU using the same text, noise, scheduler and VAE."""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from statistics import median

import torch
from torch import nn
from PIL import Image, ImageDraw, ImageFont

from .verify_vision import FinalImage, Stem, stream_blocks

PROMPT = "A photograph of a red fox standing in fresh snow in a pine forest, soft morning light, detailed wildlife photography"
METHODS = ("resident", "diffusers-prefetch", "relay-retain")
SUPPLY_METHODS = ("diffusers-prefetch", "relay-retain", "relay-ram")
NODE_METHODS = ("relay-ram-nodes", "diffusers-prefetch", "relay-ram")
STORAGE_METHODS = ("diffusers-disk", "relay-file-bounded", "diffusers-prefetch")
MIB = 2**20
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"


class ConditionalStage(nn.Module):
    def __init__(self, block, role):
        super().__init__()
        self.block = block
        self.role = role

    def forward(self, state, temb, context):
        x, skips = state
        cond = {"encoder_hidden_states": context} if getattr(self.block, "has_cross_attention", False) else {}
        if self.role == "down":
            x, extra = self.block(x, temb=temb, **cond)
            return x, skips + extra
        if self.role == "mid":
            return self.block(x, temb, **cond), skips
        count = len(self.block.resnets)
        x = self.block(x, temb=temb, res_hidden_states_tuple=skips[-count:], **cond)
        return x, skips[:-count]


MATCH_METHODS = ("mmgp", "accelerate-disk", "relay-file-bounded", "relay-file-reload")


def matched_backend(unet, method, scratch, resident_mib):
    # Keep real weights resident; native offload hooks handle the other leaves.
    leaves = {m: n for n, m in unet.named_modules() if list(m.parameters(recurse=False))}
    order = {}
    def record(module, inputs):
        order.setdefault(module, len(order))
    hooks = [m.register_forward_pre_hook(record) for m in leaves]
    try:
        unet(torch.zeros(1, 4, 8, 8), 1, encoder_hidden_states=torch.zeros(1, 77, 768))
    finally:
        for hook in hooks:
            hook.remove()
    if set(order) != set(leaves):
        raise RuntimeError("U-Net contains untraced weights")
    remaining = resident_mib * MIB
    streamed = []
    for module in order:
        size = sum(p.numel() * p.element_size() for p in module.parameters(recurse=False))
        if list(module.children()):
            raise ValueError("Cannot independently place non-leaf weights")
        if size <= remaining:
            module.cuda()
            remaining -= size
        else:
            streamed.append((module, size))
    if method == "accelerate-disk":
        from accelerate import disk_offload
        for module, _ in streamed:
            disk_offload(module, str(scratch / leaves[module]), execution_device=torch.device("cuda:0"))
        return lambda x, t, c: unet(x, t, encoder_hidden_states=c).sample, None
    from mmgp import offload
    class Tower(nn.Module):
        def __init__(self):
            super().__init__()
            groups = []
            used = 0
            for module, size in streamed:
                if not groups or used + size > 64 * MIB:
                    groups.append(nn.ModuleList())
                    used = 0
                groups[-1].append(module)
                used += size
            self.groups = nn.ModuleList(groups)

        def forward(self, x, t, context):
            return unet(x, t, encoder_hidden_states=context).sample

    wrapper = Tower()
    offload.all({"transformer": wrapper}, budgets={"transformer": 64}, pinnedMemory=True,
                quantizeTransformer=False, convertWeightsFloatTo=None, asyncTransfers=True)
    torch.set_default_device("cpu")
    return wrapper, None


def backend(unet, method, scratch, resident_mib=0):
    if method in ("mmgp", "accelerate-disk"):
        return matched_backend(unet, method, scratch, resident_mib)
    if method in ("relay-retain", "relay-ram", "relay-ram-nodes", "relay-file-bounded", "relay-file-reload"):
        blocks = [ConditionalStage(b, "down") for b in unet.down_blocks]
        blocks.append(ConditionalStage(unet.mid_block, "mid"))
        blocks.extend(ConditionalStage(b, "up") for b in unet.up_blocks)
        head = FinalImage(unet.conv_norm_out, unet.conv_act, unet.conv_out)
        policy = "nodes" if method == "relay-ram-nodes" else "packed"
        runner = stream_blocks(Stem(unet.conv_in), head, blocks, scratch, 2048, pool_policy=policy,
                               host_budget="128MiB" if method.startswith("relay-file-") else None)
        if method == "relay-file-reload":
            runner.retain_weights = False
        runner.preload_seconds = 0.0
        if method in ("relay-ram", "relay-ram-nodes"):
            start = perf_counter()
            weights = [bytearray(size) for _, size in runner.layouts]
            for i, payload in enumerate(weights):
                runner.read_layer(i, memoryview(payload))
            runner.preload_seconds = perf_counter() - start

            def read_from_ram(i, target):
                target[:] = weights[i]

            runner.read_layer = read_from_ram
        unet.time_embedding.cuda()
        def predict(x, t, context):
            temb = unet.time_embedding(unet.time_proj(t.expand(x.shape[0])))
            return runner(x, temb=temb, context=context)
        return predict, runner
    if method == "resident":
        unet.cuda()
    else:
        from diffusers.hooks import apply_group_offloading
        apply_group_offloading(unet, onload_device=torch.device("cuda:0"), offload_type="block_level",
                               num_blocks_per_group=1, use_stream=True,
                               record_stream=method == "diffusers-disk",
                               offload_to_disk_path=str(scratch) if method == "diffusers-disk" else None)
    return lambda x, t, context: unet(x, t, encoder_hidden_states=context).sample, None


def decode(vae, latent):
    image = vae.decode(latent.cuda() / vae.config.scaling_factor).sample
    if not torch.isfinite(image).all():
        raise ValueError("Nonfinite VAE output")
    return ((image[0].clamp(-1, 1)+1)*127.5).round().byte().permute(1,2,0).cpu().contiguous()


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def run(args, scratch):
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    folder = args.checkpoint
    setup_start = perf_counter()
    tokenizer = CLIPTokenizer.from_pretrained(folder / "tokenizer", local_files_only=True)
    text = CLIPTextModel.from_pretrained(folder / "text_encoder", local_files_only=True).eval()
    vae = AutoencoderKL.from_pretrained(folder / "vae", local_files_only=True).eval().cuda()
    if args.method in MATCH_METHODS:
        # Safetensors pages remain file backed while each block is exported and released.
        from safetensors.torch import load_file
        with torch.device("meta"):
            unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(folder / "unet")).eval()
        unet.load_state_dict(load_file(folder / "unet/diffusion_pytorch_model.safetensors"), assign=True)
    else:
        unet = UNet2DConditionModel.from_pretrained(folder / "unet", local_files_only=True).eval()
    sizes = {k: sum(p.numel()*p.element_size() for p in m.parameters())
             for k,m in (("unet",unet),("vae",vae),("text_encoder",text))}
    scheduler = DDIMScheduler.from_pretrained(folder / "scheduler", local_files_only=True)
    predict, runner = backend(unet, args.method, scratch, args.resident_mib)
    torch.cuda.synchronize()
    setup_seconds = perf_counter() - setup_start
    rows = []
    run_hashes = []
    for idx in range(args.runs):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_stats()
        start = perf_counter()
        ids = tokenizer(["", PROMPT], padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
        context = text(ids).last_hidden_state.cuda()
        scheduler.set_timesteps(50, device="cuda")
        x = torch.randn((1,4,48,48), generator=torch.Generator(device="cuda").manual_seed(42), device="cuda")
        x *= scheduler.init_noise_sigma
        frames = [x.cpu()]
        transfers = []
        for t in scheduler.timesteps[:3] if args.probe else scheduler.timesteps:
            model_input = scheduler.scale_model_input(torch.cat([x,x]), t)
            negative, positive = predict(model_input,t,context).chunk(2)
            if runner:
                transfers.append(runner.last_transfer_bytes)
            x = scheduler.step(negative+7.5*(positive-negative), t, x, eta=0).prev_sample
            frames.append(x.cpu())
        pixels = decode(vae,x)
        torch.cuda.synchronize()
        seconds = perf_counter()-start
        after = torch.cuda.memory_stats()
        rows.append(dict(seconds=seconds, peak_allocated_mib=after["allocated_bytes.all.peak"]/MIB,
                         peak_reserved_mib=after["reserved_bytes.all.peak"]/MIB,
                         cumulative_gib=(before["allocated_bytes.all.current"]+after["allocated_bytes.all.allocated"]
                                         -before["allocated_bytes.all.allocated"])/2**30))
        run_hashes.append(digest(pixels))
        if runner:
            rows[-1]["h2d_weight_bytes_per_step"] = transfers
        print(args.method, idx+1, f"{seconds:.3f} s", flush=True)
        if args.probe:
            probe = dict(method=args.method, resident_mib=args.resident_mib,
                         peak_mib=rows[-1]["peak_allocated_mib"])
            (args.work / f"{args.method}-{args.resident_mib}.json").write_text(json.dumps(probe))
            return
        del context, x, model_input, negative, positive
    trajectory = torch.stack(frames)
    if not torch.isfinite(trajectory).all() or len(set(run_hashes)) != 1:
        raise ValueError("Non-finite trajectory or unstable repeated output")
    refpath = args.work / "reference.pt"
    if args.method == "resident":
        torch.save((trajectory,pixels), refpath)
    ref, ref_pixels = torch.load(refpath, map_location="cpu", weights_only=True)
    if not torch.equal(ref[0], trajectory[0]):
        raise ValueError("Seed mismatch")
    images = {}
    for step in (0,1,10,25,50):
        image = pixels if step == 50 else decode(vae,trajectory[step])
        Image.fromarray(image.numpy()).save(args.work / f"{args.method}-{step}.png")
        images[step] = digest(image)
    report = dict(method=args.method, checkpoint_revision=(folder/"revision.txt").read_text().strip() if (folder/"revision.txt").exists() else None,
                  gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),scheduler="DDIM", steps=50,
                  seed=42, width=384,height=384,dtype="float32",guidance=7.5,prompt=PROMPT,
                  weight_bytes=sizes, runs=rows,warm_seconds=median(r["seconds"] for r in rows[1:]),
                  max_abs_latent_error=(trajectory-ref).abs().max().item(),
                  unequal_final_rgb_values=int((pixels!=ref_pixels).sum()),
                  max_rgb_error=int((pixels.short()-ref_pixels.short()).abs().max()),
                  image_sha256=images, run_rgb8_sha256=run_hashes)
    report.update(setup_seconds=setup_seconds, first_image_including_setup=setup_seconds + rows[0]["seconds"])
    if args.ram_limit_gib:
        import psutil
        memory = psutil.Process().memory_info()
        report.update(private_limit_gib=args.ram_limit_gib, peak_private_mib=memory.peak_pagefile/MIB,
                      peak_working_set_mib=memory.peak_wset/MIB, resident_target_mib=args.resident_mib)
    if args.method == "diffusers-disk":
        report["offload_files"] = len(list(scratch.rglob("*.safetensors")))
        if not report["offload_files"]:
            raise ValueError("Diffusers did not create disk-offload files")
    if runner:
        report.update(pool_limit_mib=2048,actual_pool_mib=runner.pool.numel()/MIB,
                      slots=runner.plan.slots, groups=runner.plan.groups, preferred=runner.preferred,
                      preload_seconds=runner.preload_seconds,
                      preloaded_bytes=sum(size for _, size in runner.layouts) if args.method in ("relay-ram", "relay-ram-nodes") else 0,
                      staging_bytes=runner.host.numel(), staging_shape=list(runner.host.shape),
                      reader_workers=runner.reader_workers, slot_bytes=runner.plan.slot_bytes,
                      block_bytes=[size for _, size in runner.layouts],
                      node_slots=runner.node_slots, final_slot_contents=runner.contents)
    (args.work/f"{args.method}.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


def publish_supply(work, output):
    reports = {m: json.loads((work / f"{m}.json").read_text()) for m in SUPPLY_METHODS}
    disk, ram = reports["relay-retain"], reports["relay-ram"]
    for field in ("actual_pool_mib", "slots", "groups", "preferred"):
        if disk[field] != ram[field]:
            raise ValueError(f"Different pool plans: {field}")
    for a, b in zip(disk["runs"], ram["runs"], strict=True):
        if a["h2d_weight_bytes_per_step"] != b["h2d_weight_bytes_per_step"]:
            raise ValueError("Different weight transfer schedules")
    publish_comparison(output, reports, "supply", ["Diffusers prefetch", "LayerRelay / file", "LayerRelay / RAM"])


def publish_nodes(work, output):
    reports = {m: json.loads((work / f"{m}.json").read_text()) for m in ("diffusers-prefetch", "relay-ram", "relay-ram-nodes")}
    packed, nodes = reports["relay-ram"], reports["relay-ram-nodes"]
    for field in ("pool_limit_mib", "preloaded_bytes", "block_bytes"):
        if nodes[field] != packed[field]:
            raise ValueError(f"Different inputs for pool policy comparison: {field}")
    publish_comparison(output, reports, "nodes", ["Diffusers prefetch", "LayerRelay / packed", "LayerRelay / nodes"])


def publish_comparison(output, reports, name, labels):
    import matplotlib.pyplot as plt

    if any(r["max_abs_latent_error"] or r["unequal_final_rgb_values"] for r in reports.values()):
        raise ValueError("Outputs differ from the resident reference")
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 2.4), layout="constrained")
    times = [r["warm_seconds"] for r in reports.values()]
    bars = ax.barh(labels, times, color=["#da884c", "#71828a", "#19756d"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(times) * 1.18)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_xlabel("Warm generation (seconds per image)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / f"{name}.png", dpi=140)
    plt.close(fig)


def publish_storage(work, output):
    reports = {m: json.loads((work / f"{m}.json").read_text()) for m in STORAGE_METHODS}
    relay = reports["relay-file-bounded"]
    if relay["staging_bytes"] > 128 * MIB or relay["preloaded_bytes"]:
        raise ValueError("Bounded file supply exceeded its host staging budget")
    publish_comparison(output, reports, "storage", ["Diffusers / disk", "LayerRelay / disk", "Diffusers / RAM"])


def publish_results(work, output):
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    reports = [json.loads((work / f"{method}.json").read_text()) for method in METHODS]
    (output / "results.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    labels = {"resident": "Resident", "diffusers-prefetch": "Diffusers prefetch", "relay-retain": "LayerRelay"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.6), layout="constrained")
    for ax, title, values in (
        (axes[0], "Warm generation (s / image)", [r["warm_seconds"] for r in reports]),
        (axes[1], "Peak allocated (GiB)", [max(v["peak_allocated_mib"] for v in r["runs"]) / 1024 for r in reports]),
    ):
        bars = ax.barh(range(len(reports)), values, color=["#71828a", "#da884c", "#19756d"])
        ax.set_yticks(range(len(reports)), [labels[r["method"]] for r in reports] if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.26)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "performance.png", dpi=130)
    plt.close(fig)
    font = ImageFont.load_default(size=19)
    for name, methods in (("layerrelay", ["relay-retain"]), ("others", METHODS[:2])):
        gallery = Image.new("RGB", (1100, 44 + len(methods) * 192), "white")
        draw = ImageDraw.Draw(gallery)
        for column, step in enumerate((0, 1, 10, 25, 50)):
            left = 162 + column * 188
            draw.text((left + 90, 20), ("Input" if step == 0 else f"Step {step}"), font=font, fill="#283743", anchor="mm")
            for row, method in enumerate(methods):
                top = 42 + row * 192
                if column == 0:
                    draw.text((6, top + 90), labels[method], font=font, fill="#105d52", anchor="lm")
                with Image.open(work / f"{method}-{step}.png") as tile:
                    gallery.paste(tile.resize((180, 180), Image.Resampling.LANCZOS), (left, top))
        gallery.save(output / f"gallery-{name}.png")
    (output / "output.png").write_bytes((work / "relay-retain-50.png").read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=(*METHODS, "relay-ram", "relay-ram-nodes", *MATCH_METHODS, "diffusers-disk"))
    p.add_argument("--probe", action="store_true", help="Record a short-run VRAM measurement")
    p.add_argument("--resident-mib", type=int, default=0)
    p.add_argument("--ram-limit-gib", type=int, help="Windows private commit limit, including model preparation")
    suites = p.add_mutually_exclusive_group()
    suites.add_argument("--supply", action="store_true", help="Compare file vs RAM supply and Diffusers against a fresh resident reference")
    suites.add_argument("--nodes", action="store_true", help="Compare RAM-backed packed and node policies with Diffusers")
    suites.add_argument("--storage", action="store_true", help="Compare local checkpoint startup and disk-backed inference")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--checkpoint",type=Path, default=Path("models/sd15"))
    p.add_argument("--work",type=Path,default=Path(".cache/sd15-comparison"))
    p.add_argument("--download", action="store_true", help="Download the pinned FP32 components before running")
    args=p.parse_args()
    if args.runs<2:
        p.error("At least one warm repeat is required")
    args.work.mkdir(parents=True,exist_ok=True)
    if args.download and not args.method:
        from huggingface_hub import snapshot_download
        snapshot_download("stable-diffusion-v1-5/stable-diffusion-v1-5", revision=REVISION,
                          local_dir=args.checkpoint, allow_patterns=["scheduler/*.json", "tokenizer/*",
                          "*/config.json", "text_encoder/model.safetensors", "unet/diffusion_pytorch_model.safetensors",
                          "vae/diffusion_pytorch_model.safetensors"])
        (args.checkpoint / "revision.txt").write_text(REVISION)
    if args.method:
        if args.ram_limit_gib:
            from .verify_host_limit import limit_current_process
            limit_current_process(args.ram_limit_gib * 2**30)
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory(dir=args.work) as tmp, torch.cuda.stream(torch.cuda.Stream()):
            run(args, Path(tmp))
    else:
        methods, publish = METHODS, publish_results
        if args.storage:
            methods, publish = ("resident", *STORAGE_METHODS), publish_storage
        elif args.nodes:
            methods, publish = ("resident", *NODE_METHODS), publish_nodes
        elif args.supply:
            methods, publish = ("resident", *SUPPLY_METHODS), publish_supply
        for m in methods:
            subprocess.run([sys.executable,"-m","benchmarks.compare_sd15",*sys.argv[1:],"--method",m],check=True)
        publish(args.work, Path("benchmarks/results/sd15"))


if __name__=="__main__":
    main()
