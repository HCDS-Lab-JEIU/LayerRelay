"""Calibrate real weight placement against the live CUDA allocation of LayerRelay."""
import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

import torch

from .compare_ddpm import MIB, configure
from .verify_vision import generate_ddpm, load_ddpm

TARGET = 83.55908203125  # MiB, baseline measured on this checkpoint
TUNABLE = ("accelerate-cpu", "accelerate-disk", "diffusers-block", "diffusers-prefetch", "mmgp", "mmgp-mixed")


def partial_offload(model, method, directory, resident_mib):
    """Keep whole parameter-owning leaves resident; install native hooks on the rest."""
    from accelerate import cpu_offload, disk_offload
    from diffusers.hooks import apply_group_offloading

    sizes = {name: sum(p.numel() * p.element_size() for p in module.parameters(recurse=False))
             for name, module in model.named_modules()}
    keep = set()
    streamed = []
    execution_order = {}
    if method == "mmgp-mixed":
        # MMGP treats its ModuleList as an ordered tower. U-Net registration
        # order can differ from execution order (e.g. the mid and up blocks).
        def record(module, _inputs):
            execution_order.setdefault(module, len(execution_order))
        hooks = [m.register_forward_pre_hook(record) for m in model.modules()]
        try:
            model(torch.zeros(1, 3, 32, 32, device="cpu"), torch.tensor(1, device="cpu"))
        finally:
            for hook in hooks:
                hook.remove()
    remaining = resident_mib * MIB
    for name, size in sizes.items():
        if size and size <= remaining:
            keep.add(name)
            remaining -= size

    def place(module, name):
        owned = {n for n in sizes if sizes[n] and (n == name or n.startswith(name + ".") or not name)}
        if not owned:
            return
        if owned <= keep:
            module.cuda()
        elif owned & keep or isinstance(module, torch.nn.ModuleList):
            if sizes[name]:
                raise ValueError(f"Cannot split direct parameters of {name}")
            for child_name, child in module.named_children():
                place(child, f"{name}.{child_name}" if name else child_name)
        elif method == "accelerate-cpu":
            cpu_offload(module, execution_device=torch.device("cuda:0"))
        elif method == "accelerate-disk":
            disk_offload(module, str(directory / name), execution_device=torch.device("cuda:0"))
        else:
            streamed.append(module)
    if not keep:
        return configure(model, method.removesuffix("-mixed"), directory, 64)
    place(model, "")
    if streamed:
        if execution_order:
            streamed.sort(key=execution_order.__getitem__)
        # One root lets Diffusers trace and prefetch the next real group
        # across U-Net stages. The original forward still handles skip tensors.
        class OffloadedGroups(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.groups = torch.nn.ModuleList(streamed)
                self.time_proj = model.time_proj

            def forward(self, x, t):
                return model(x, t).sample

        wrapper = OffloadedGroups()
        if method == "mmgp-mixed":
            from mmgp import offload
            offload.all({"transformer": wrapper}, budgets={"transformer": 64}, pinnedMemory=True,
                        quantizeTransformer=False, convertWeightsFloatTo=None, asyncTransfers=True)
        else:
            apply_group_offloading(wrapper, onload_device=torch.device("cuda:0"),
                                   offload_type="block_level", num_blocks_per_group=1,
                                   use_stream=method == "diffusers-prefetch")
        return wrapper, None
    return lambda x, t: model(x, t).sample, None


def configure_candidate(model, method, directory, spec):
    if "resident_mib" in spec:
        return partial_offload(model, method, directory, spec["resident_mib"])
    if "group" in spec:
        from diffusers.hooks import apply_group_offloading
        apply_group_offloading(model, onload_device=torch.device("cuda:0"), offload_type="block_level",
                               num_blocks_per_group=spec["group"], block_modules=spec.get("block_modules"),
                               use_stream=method == "diffusers-prefetch")
        return lambda x, t: model(x, t).sample, None
    return configure(model, method, directory, spec.get("budget_mib", 64))


@torch.inference_mode()
def probe(folder, method, spec, scratch):
    from diffusers import DDPMScheduler
    model = load_ddpm(folder)
    scheduler = DDPMScheduler.from_pretrained(folder, local_files_only=True)
    predict, _ = configure_candidate(model, method, scratch, spec)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    generate_ddpm(predict, scheduler, steps=4)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / MIB
    if method.startswith("mmgp"):
        from mmgp import offload
        offload.last_offload_obj.release()
        torch.set_default_device("cpu")
    return peak


def calibrate(folder, method, output):
    rows = []
    def test(spec):
        for row in rows:
            if row["settings"] == spec:
                return row["peak_mib"]
        gc.collect()
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        if torch.cuda.memory_allocated() > 0:
            raise RuntimeError(f"Live CUDA allocations between trials: {torch.cuda.memory_allocated()}")
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            peak = probe(folder, method, spec, Path(tmp))
        rows.append(dict(settings=spec, peak_mib=peak))
        (output / f"{method}-sweep.json").write_text(json.dumps(rows, indent=2))
        print(method, spec, round(peak, 3), flush=True)
        return peak

    if method.startswith("diffusers"):
        for group in ([1, 2] if method == "diffusers-block" else [1]):
            for nested in ([], ["mid_block"]):
                test(dict(group=group, block_modules=nested))
    # The CPU and disk hooks use the same weight layout. Measure disk again
    # around the CPU optimum to avoid exporting dozens of equivalent shards.
    if method == "accelerate-disk" and (output / "accelerate-cpu-sweep.json").exists():
        cpu = json.loads((output / "accelerate-cpu-sweep.json").read_text())
        center = min(cpu, key=lambda r: abs(r["peak_mib"] - TARGET))["settings"]["resident_mib"]
        for value in (0, center - 1, center - .125, center, center + .125, center + 1):
            test(dict(resident_mib=value))
        return
    if method == "mmgp":
        for value in (32, 48, 64, 80, 96, *range(100, 138)):
            test(dict(budget_mib=value))
        return
    def nearest_residency():
        candidates = (r for r in rows if "resident_mib" in r["settings"])
        return min(candidates, key=lambda r: abs(r["peak_mib"] - TARGET))["settings"]["resident_mib"]
    for value in range(0, 77, 8):
        test(dict(resident_mib=value))
    center = nearest_residency()
    for value in range(max(0, center - 7), center + 8):
        test(dict(resident_mib=value))
    center = nearest_residency()
    for i in range(-7, 8):
        test(dict(resident_mib=max(0, center + i / 8)))
    best = min(rows, key=lambda r: abs(r["peak_mib"] - TARGET))
    print("Selected", method, best, flush=True)


def run_trials(args):
    from .compare_ddpm import METHODS
    methods = [*METHODS, "diffusers-prefetch-native", "mmgp-mixed"]
    for number, order in enumerate((methods, methods[::-1]), 1):
        dest = args.output / f"trial-{number}"
        dest.mkdir(exist_ok=True)
        if number == 2:
            shutil.copyfile(args.output / "trial-1/resident.pt", dest / "resident.pt")
        for label in order:
            command = [sys.executable, "-m", "benchmarks.compare_ddpm", "--runs", "3",
                       "--checkpoint", str(args.checkpoint), "--match-dir", str(args.output),
                       "--output", str(dest), "--method", label.removesuffix("-native")]
            if label.endswith("-native"):
                command.append("--native-groups")
            subprocess.run(command, check=True)


def confirm_matched(args):
    dest = args.output / "trial-3"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(args.output / "trial-1/resident.pt", dest / "resident.pt")
    order = ("diffusers-prefetch", "accelerate-cpu", "relay-retain", "accelerate-disk",
             "mmgp-mixed", "diffusers-block", "relay-reload")
    for method in order:
        initial = [json.loads((args.output / f"trial-{i}/{method}.json").read_text()) for i in (1, 2)]
        peak = max(c["allocated_mib"] for row in initial for c in row["calls"])
        if abs(peak - TARGET) <= 1:
            subprocess.run([sys.executable, "-m", "benchmarks.compare_ddpm", "--runs", "7",
                            "--checkpoint", str(args.checkpoint), "--match-dir", str(args.output),
                            "--output", str(dest), "--method", method], check=True)


def summarize_trials(output):
    sweeps = {path.stem.removesuffix("-sweep"): json.loads(path.read_text())
              for path in sorted(output.glob("*-sweep.json"))}
    report = {"target_peak_mib": TARGET, "sweeps": sweeps, "results": {}}
    expected = None
    for path in sorted((output / "trial-1").glob("*.json")):
        trials = [json.loads((output / f"trial-{i}" / path.name).read_text()) for i in (1, 2)]
        third = output / "trial-3" / path.name
        if third.exists():
            trials.append(json.loads(third.read_text()))
        if any(t["selected_settings"] != trials[0]["selected_settings"] for t in trials):
            raise ValueError(f"Placement changed between runs for {path.stem}")
        warm_ms = [c["seconds"] * 1000 / r["steps"] for r in trials for c in r["calls"][1:]]
        hashes = {r["sha256_rgb8"] for r in trials}
        if expected is None:
            expected = hashes
        if hashes != expected or len(hashes) != 1:
            raise ValueError(f"Pixel mismatch for {path.stem}")
        report["results"][path.stem] = dict(
            peak_mib=max(c["allocated_mib"] for r in trials for c in r["calls"]),
            median_ms_per_step=median(warm_ms), warm_range_ms=[min(warm_ms), max(warm_ms)],
            mean_forward_h2d_mib=sum(r["warm_forward_h2d_bytes"] for r in trials) / (len(trials) * MIB),
            trials=trials)
    if not expected:
        raise ValueError("No completed trials")
    (output / "matched-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*TUNABLE, "suite", "timings", "confirm", "summary"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/ddpm-cifar10-32"))
    parser.add_argument("--output", type=Path, default=Path(".cache/ddpm-matched"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.method == "summary":
        summarize_trials(args.output)
    elif args.method == "confirm":
        confirm_matched(args)
        summarize_trials(args.output)
    elif args.method in ("suite", "timings"):
        if args.method == "suite":
            for method in TUNABLE:
                subprocess.run([sys.executable, "-m", "benchmarks.match_ddpm", method, "--checkpoint",
                                str(args.checkpoint), "--output", str(args.output)], check=True)
        run_trials(args)
        confirm_matched(args)
        summarize_trials(args.output)
    else:
        torch.set_num_threads(4)
        with torch.cuda.stream(torch.cuda.Stream()):
            calibrate(args.checkpoint, args.method, args.output)
