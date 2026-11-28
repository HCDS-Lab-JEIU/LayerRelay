"""Compare inference backends on the same pretrained CIFAR-10 DDPM trajectory."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import torch
from PIL import Image

from .verify_vision import generate_ddpm, load_ddpm, stream_ddpm

METHODS = ("resident", "accelerate-cpu", "accelerate-disk", "diffusers-block",
           "diffusers-prefetch", "mmgp", "relay-reload", "relay-retain", "tensorrt")
MIB = 2**20


def configure(model, method, directory, budget):
    device = torch.device("cuda:0")
    if method.startswith("relay-"):
        runner, predict = stream_ddpm(model, directory, budget)
        runner.retain_weights = method == "relay-retain"
        return predict, runner
    if method == "tensorrt":
        from .ddpm_tensorrt import build_ddpm_engine
        return build_ddpm_engine(model, directory), None
    if method == "resident":
        model.to(device)
    elif method == "accelerate-cpu":
        from accelerate import cpu_offload
        cpu_offload(model, execution_device=device)
    elif method == "accelerate-disk":
        from accelerate import disk_offload
        disk_offload(model, str(directory), execution_device=device)
    elif method == "mmgp":
        from mmgp import offload
        offload.all({"transformer": model}, budgets={"transformer": budget}, pinnedMemory=True,
                    quantizeTransformer=False, convertWeightsFloatTo=None, asyncTransfers=True)
    elif method == "zero3":
        import deepspeed
        import torch.distributed as dist
        os.environ["LOCAL_RANK"] = "0"
        backend = "nccl" if dist.is_nccl_available() else "gloo"
        dist.init_process_group(backend, init_method=(directory / "store").resolve().as_uri(),
                                rank=0, world_size=1)
        # ZeRO expresses limits in parameter elements. The checkpoint is FP32.
        elements = budget * MIB // 4
        config = {"train_micro_batch_size_per_gpu": 1, "zero_optimization": {
            "stage": 3, "offload_param": {"device": "cpu", "pin_memory": True},
            "stage3_max_live_parameters": elements, "stage3_prefetch_bucket_size": elements // 4,
            "stage3_param_persistence_threshold": 0}}
        model, _, _, _ = deepspeed.initialize(model=model, config=config)
        model.eval()
    else:
        from diffusers.hooks import apply_group_offloading
        apply_group_offloading(model, onload_device=device, offload_type="block_level",
                               num_blocks_per_group=1, use_stream=method == "diffusers-prefetch")
    return lambda x, t: model(x, t).sample, None


def profile_step(predict, directory):
    """Capture DMA bytes for one warmed U-Net call, outside the timing trials."""
    x = torch.zeros(1, 3, 32, 32, device="cuda")
    t = torch.tensor(1, device="cuda")
    for _ in range(3):
        predict(x, t)
    sentinel = torch.zeros(8191, dtype=torch.uint8, device="cpu", pin_memory=True)
    target = torch.empty_like(sentinel, device="cuda")
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profiler:
        predict(x, t)
        torch.cuda.synchronize()
        target.copy_(sentinel, non_blocking=True)
        torch.cuda.synchronize()
    trace = directory / "trace.json"
    profiler.export_chrome_trace(str(trace))
    transfers = [event["args"]["bytes"] for event in json.loads(trace.read_text())["traceEvents"]
                 if event.get("cat") == "gpu_memcpy" and "HtoD" in event["name"]]
    if sentinel.numel() not in transfers:
        raise RuntimeError("CUDA profiler did not record the calibration transfer")
    return sum(transfers) - sentinel.numel()


@torch.inference_mode()
def measure(args, directory):
    from diffusers import DDPMScheduler
    import pynvml

    torch.set_num_threads(4)
    torch.cuda.init()
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    def used():
        return pynvml.nvmlDeviceGetMemoryInfo(gpu).used / MIB
    baseline_mib = used()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model = load_ddpm(args.checkpoint)
    scheduler = DDPMScheduler.from_pretrained(args.checkpoint, local_files_only=True)
    settings = None
    if args.match_dir:
        from .match_ddpm import TARGET, TUNABLE, configure_candidate
        if args.method in TUNABLE:
            sweep = json.loads((args.match_dir / f"{args.method}-sweep.json").read_text())
            if args.native_groups:
                sweep = [r for r in sweep if "group" in r["settings"] and r["peak_mib"] <= TARGET]
                if not sweep:
                    raise ValueError("No native group configuration below the target")
            settings = min(sweep, key=lambda row: abs(row["peak_mib"] - TARGET))["settings"]
            predict, runner = configure_candidate(model, args.method, directory, settings)
        elif args.method == "tensorrt":
            from .ddpm_tensorrt import build_ddpm_engine
            predict, runner = build_ddpm_engine(model, directory, track_allocations=True), None
        else:
            predict, runner = configure(model, args.method, directory, args.budget_mib)
    else:
        predict, runner = configure(model, args.method, directory, args.budget_mib)
    if args.transfer_only:
        data = {"method": args.method, "warm_forward_h2d_bytes": profile_step(predict, directory)}
        (args.output / f"{args.method}-transfer.json").write_text(json.dumps(data), encoding="utf-8")
        return
    torch.cuda.synchronize()
    setup = perf_counter() - start
    rows = []
    reference_path = args.output / "resident.pt"
    reference = None if args.method == "resident" else torch.load(reference_path, weights_only=True)
    for _ in range(args.runs):
        torch.cuda.reset_peak_memory_stats()
        samples = [used()]
        stop = Event()
        def poll():
            while not stop.wait(0.01):
                samples.append(used())
        monitor = Thread(target=poll)
        monitor.start()
        try:
            before = torch.cuda.memory_stats()
            start = perf_counter()
            trajectory = generate_ddpm(predict, scheduler)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            after = torch.cuda.memory_stats()
            samples.append(used())
        finally:
            stop.set()
            monitor.join()
        if not torch.isfinite(trajectory).all():
            raise ValueError("Non-finite output")
        if reference is None:
            reference = trajectory
            torch.save(reference, reference_path)
        error = (trajectory - reference).abs().max().item()
        torch.testing.assert_close(trajectory, reference, rtol=1e-5, atol=1e-5)
        rows.append(dict(seconds=seconds, max_abs_error=error,
                         start_live_bytes=before["allocated_bytes.all.current"],
                         new_allocation_bytes=after["allocated_bytes.all.allocated"] - before["allocated_bytes.all.allocated"],
                         end_live_bytes=after["allocated_bytes.all.current"],
                         device_sampled_peak_mib=max(samples),
                         allocated_mib=torch.cuda.max_memory_allocated()/MIB,
                         reserved_mib=torch.cuda.max_memory_reserved()/MIB))
    pixels = ((trajectory[-1, 0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
    label = args.method + ("-native" if args.native_groups else "")
    Image.fromarray(pixels).save(args.output / f"{label}.png")
    packages = {name: version(name) for name in ("torch", "diffusers", "accelerate")}
    if args.method.startswith("mmgp"):
        packages["mmgp"] = version("mmgp")
    if args.method == "zero3":
        packages["deepspeed"] = version("deepspeed")
    result = dict(method=args.method, packages=packages, gpu=torch.cuda.get_device_name(),
                  seed=42, steps=50, dtype="float32", batch=1, setup_seconds=setup, calls=rows,
                  baseline_device_mib=baseline_mib, warm_forward_h2d_bytes=profile_step(predict, directory),
                  median_warm_ms_per_step=statistics.median(r["seconds"] for r in rows[1:])*1000/50,
                  sha256_rgb8=hashlib.sha256(pixels.tobytes()).hexdigest())
    if runner:
        result.update(pool_bytes=runner.pool.numel(), last_step_weight_bytes=runner.last_transfer_bytes)
    if args.match_dir:
        result.update(target_peak_mib=TARGET, selected_settings=settings)
    if args.method == "tensorrt":
        packages["tensorrt"] = version("tensorrt-cu12-bindings")
        ref_pixels = ((reference[-1, 0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
        result.update(predict.metadata, different_rgb_values=int((pixels != ref_pixels).sum()))
    (args.output / f"{label}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(args.method, result["median_warm_ms_per_step"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("models/ddpm-cifar10-32"))
    p.add_argument("--output", type=Path, default=Path(".cache/ddpm-comparison"))
    p.add_argument("--method", choices=(*METHODS, "zero3", "mmgp-mixed"))
    p.add_argument("--transfer-only", action="store_true")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--budget-mib", type=int, default=64)
    p.add_argument("--match-dir", type=Path, help="Use measured sweeps from benchmarks.match_ddpm")
    p.add_argument("--native-groups", action="store_true",
                   help="Select the closest stock Diffusers group policy below the target")
    args = p.parse_args()
    if args.runs < 2:
        p.error("At least two runs are needed")
    if args.method == "mmgp-mixed" and not args.match_dir:
        p.error("mmgp-mixed requires a calibration directory")
    if args.native_groups and (not args.match_dir or args.method not in ("diffusers-block", "diffusers-prefetch")):
        p.error("--native-groups requires a Diffusers method and --match-dir")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.method:
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            try:
                with torch.cuda.stream(torch.cuda.Stream()):
                    measure(args, Path(tmp))
            finally:
                if torch.distributed.is_initialized():
                    torch.distributed.destroy_process_group()
    else:
        for method in METHODS:
            subprocess.run([sys.executable, "-m", "benchmarks.compare_ddpm", *sys.argv[1:],
                            "--method", method], check=True)


if __name__ == "__main__":
    main()
