"""Measure SD1.5 under a common Windows commit limit and calibrate real GPU weight placement."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def measure_reference(base, work, method):
    run = subprocess.run([*base, "--method", method])
    if run.returncode:
        failure = dict(method=method, status="failed", exit_code=run.returncode)
        (work / f"{method}.json").write_text(json.dumps(failure))


def publish(work, target, sweeps):
    import matplotlib.pyplot as plt
    labels = {"relay-file-bounded": "LayerRelay / retain", "relay-file-reload": "LayerRelay / reload",
              "mmgp": "MMGP", "accelerate-disk": "Accelerate / disk", "diffusers-disk": "Diffusers / disk",
              "relay-ram-nodes": "LayerRelay / RAM nodes"}
    results = {m: json.loads((work / f"{m}.json").read_text()) for m in labels}
    reference = json.loads((work / "resident.json").read_text())
    expected = reference["run_rgb8_sha256"][0]
    completed = {m: r for m, r in results.items() if r.get("status") != "failed"}
    for report in completed.values():
        report["all_final_rgb_match_reference"] = all(h == expected for h in report["run_rgb8_sha256"])
    output = Path("benchmarks/results/sd15")
    (output / "matched.json").write_text(json.dumps(dict(target_mib=target, reference_rgb8=expected, calibration=sweeps,
                                                         results=results), indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
    for ax, key, title in zip(axes, ["first_image_including_setup", "warm_seconds"],
                              ["First image from checkpoint (s)", "Warm generation (s / image)"]):
        values = [r[key] for r in completed.values()]
        bars = ax.barh(range(len(values)), values, color=["#19756d", "#74a59c", "#526d89", "#bb8040", "#9f7089"])
        ax.set_yticks(range(len(values)), [labels[m] for m in completed] if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.3)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "matched.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path(".cache/sd15-matched"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/sd15"))
    parser.add_argument("--ram-limit-gib", type=int, default=12)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    base = [sys.executable, "-u", "-m", "benchmarks.compare_sd15", "--work", str(args.work),
            "--checkpoint", str(args.checkpoint), "--ram-limit-gib", str(args.ram_limit_gib)]
    def measure(method, *extra):
        subprocess.run([*base, "--method", method, *extra], check=True)
    def read(name):
        return json.loads((args.work / f"{name}.json").read_text())
    measure("resident")
    measure("relay-file-bounded")
    relay = read("relay-file-bounded")
    target = max(r["peak_allocated_mib"] for r in relay["runs"])
    sweeps = {}
    for method in ("mmgp", "accelerate-disk"):
        budget = 1850
        trials = []
        for _ in range(5):
            measure(method, "--probe", "--resident-mib", str(budget))
            row = read(f"{method}-{budget}")
            trials.append(row)
            delta = target - row["peak_mib"]
            budget = max(1, round(budget + delta))
            if abs(delta) <= 2 or budget in {r["resident_mib"] for r in trials}:
                break
        sweeps[method] = trials
        best = min(trials, key=lambda r: abs(target-r["peak_mib"]))
        measure(method, "--resident-mib", str(best["resident_mib"]))
    measure("relay-file-reload")
    for method in ("diffusers-disk", "relay-ram-nodes"):
        measure_reference(base, args.work, method)
    publish(args.work, target, sweeps)


if __name__ == "__main__":
    main()
