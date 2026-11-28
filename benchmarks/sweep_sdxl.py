"""Descend Windows private-commit ceilings and confirm adjacent pass/fail points on a 1-GiB grid."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile


def publish(work):
    import matplotlib.pyplot as plt
    from importlib.metadata import version
    from .sdxl_limit import PROMPT, REVISION

    summary = json.loads((work/"summary.json").read_text())
    reference = summary["runs"][0]
    for row in summary["runs"]:
        if row["status"] == "ok":
            row["matches_reference"] = all(row[key] == reference[key] for key in ("rgb_sha256", "latent_sha256"))
        if row.get("exit_code") in (3221225477,-1073741819):
            row["error"] = "Windows access violation (0xC0000005); cause not established"
    output = Path("benchmarks/results/sdxl-turbo")
    output.mkdir(parents=True, exist_ok=True)
    summary.update(checkpoint="stabilityai/sdxl-turbo",revision=REVISION,seed=42,
                   prompt=PROMPT,width=512,height=512,steps=4,guidance_scale=0,dtype="float32",
                   gpu="NVIDIA GeForce RTX 2070 SUPER",gpu_limit_mib=5632,
                   weight_bytes={"text_encoder":492241920,"text_encoder_2":2778639360,
                                 "unet":10269854736,"vae":334615452},
                   packages={p:version(p) for p in ("torch","diffusers","transformers","accelerate","mmgp")})
    labels = {"relay":"LayerRelay","accelerate":"Accelerate","mmgp":"MMGP / pinned","mmgp-mapped":"MMGP / mapped"}
    fig, axes = plt.subplots(1,2,figsize=(9,2.5),layout="constrained")
    caps, times = [], []
    for method, boundary in summary["bounds"].items():
        high, budget = boundary["high"], boundary["resident_budget_mib"]
        rows = [r for r in summary["runs"] if r["method"]==method and r["ram_gib"]==high and r["status"]=="ok"]
        caps.append(high)
        times.append(median(r["seconds"] for r in rows))
        boundary.update(first_image_seconds=[r["seconds"] for r in rows],median_seconds=times[-1])
        if method=="relay":
            image = work/f"{method}-{high}g-{budget}m-confirm.png"
            (output/"output.png").write_bytes(image.read_bytes())
    for ax, values, title, fmt in zip(axes,[caps,times],["Lowest passing cap (GiB)", "First image at that cap (s)"],["%d","%.1f"]):
        bars=ax.barh([labels[m] for m in summary["bounds"]],values,color=["#19756d","#af7a49","#516f8c","#7e8fa3"])
        ax.invert_yaxis()
        ax.set_xlim(0,max(values)*1.28)
        ax.bar_label(bars,fmt=fmt,padding=4)
        ax.set_title(title)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(output/"boundaries.png",dpi=135)
    plt.close(fig)
    (output/"results.json").write_text(json.dumps(summary,indent=2)+"\n")


def trial(work, method, ram, resident, label):
    tag = f"{method}-{ram}g-{resident}m-{label}"
    output = work/(tag+".json")
    log = work/(tag+".log")
    if output.exists():
        cached = json.loads(output.read_text())
        if cached["status"]=="ok" or cached.get("error"):
            return cached
        code = cached["exit_code"]
    else:
        with tempfile.TemporaryDirectory(dir=work) as scratch, log.open("w",encoding="utf-8") as handle:
            cmd = [sys.executable,"-u","-X","faulthandler","-m","benchmarks.sdxl_limit","--method",method,
                   "--ram-gib",str(ram),"--resident-mib",str(resident),"--output",str(output),"--scratch",scratch]
            code = subprocess.run(cmd,stdout=handle,stderr=subprocess.STDOUT).returncode
    if code:
        lines = log.read_text(errors="replace").splitlines()
        stage = next((s for s in reversed(lines) if s.startswith("STAGE")), "before text encoding")
        error = next((s.strip() for s in reversed(lines) if any(x in s for x in
                      ("MemoryError","RuntimeError:","AcceleratorError:","ValueError:","OSError:","Exception:"))), lines[-1])
        data = dict(status="failed",method=method,ram_gib=ram,exit_code=code,error=error,stage=stage)
        output.write_text(json.dumps(data,indent=2))
    data = json.loads(output.read_text())
    print(tag, data["status"], data.get("peak_gpu_mib"), data.get("seconds"), data.get("error",""),flush=True)
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=Path(".cache/sdxl-turbo-sweep"))
    p.add_argument("--resume",action="store_true",help="Reuse completed trials from the same experiment")
    p.add_argument("--download",action="store_true",help="Download the pinned FP32 SDXL-Turbo components")
    args=p.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download
        from .sdxl_limit import REVISION
        folder = Path("models/sdxl-turbo")
        snapshot_download("stabilityai/sdxl-turbo", revision=REVISION, local_dir=folder,
                          allow_patterns=["model_index.json","scheduler/*.json","tokenizer/*","tokenizer_2/*",
                                          "*/config.json","text_encoder/model.safetensors",
                                          "text_encoder_2/model.safetensors","unet/diffusion_pytorch_model.safetensors",
                                          "vae/diffusion_pytorch_model.safetensors"])
        (folder/"revision.txt").write_text(REVISION)
    work=args.work
    work.mkdir(parents=True,exist_ok=True)
    if any(work.iterdir()) and not args.resume:
        p.error("Use a fresh --work directory or --resume to reuse measurements")
    all_runs = []
    bounds = {}
    ref = None
    for method in ("relay","accelerate","mmgp","mmgp-mapped"):
        budget = 0 if ref is None else round(target-800)
        high = 24
        samples=[]
        for k in range(6):
            row=trial(work,method,high,budget,"cal")
            all_runs.append(row)
            if row["status"] != "ok":
                if method != "relay" and "cuda" in row["error"].lower() and "out of memory" in row["error"].lower():
                    budget -= 192
                    continue
                raise RuntimeError(f"Calibration failed: {row}")
            if ref is None:
                ref=row
                target=row["peak_gpu_mib"]
            if row["rgb_sha256"] != ref["rgb_sha256"] or row["latent_sha256"] != ref["latent_sha256"]:
                print(f"{method} at {budget} MiB produced a different output; exclude this placement",flush=True)
                budget += 4 if k % 2 else -8
                continue
            samples.append((abs(row["peak_gpu_mib"]-target),budget,row))
            if samples[-1][0] < 16 or method=="relay":
                break
            budget += round(target-row["peak_gpu_mib"])
        _,budget,row=min(samples,key=lambda s:s[0])
        low=0
        candidate=max(1,min(high-1,int(row["peak_private_mib"]//1024)))
        initial = candidate
        while high-low>1:
            row=trial(work,method,candidate,budget,"grid")
            all_runs.append(row)
            if row["status"]=="ok":
                if row["rgb_sha256"]!=ref["rgb_sha256"] or row["latent_sha256"]!=ref["latent_sha256"]:
                    raise RuntimeError(f"Output mismatch at {candidate} GiB")
                high=candidate
            else:
                if not any(k in row["error"].lower() for k in ("memory","allocate","paging file","1455","페이지","cublas_status_execution_failed")) and row["exit_code"] not in (3221225477,-1073741819):
                    raise RuntimeError(row)
                low=candidate
            if candidate==initial and high-low>1:
                candidate += 1 if candidate==low else -1
            else:
                candidate=(high+low)//2
        for cap in (low,high):
            repeat=trial(work,method,cap,budget,"confirm")
            all_runs.append(repeat)
            if (repeat["status"]=="ok") != (cap==high):
                raise RuntimeError(f"Unstable boundary: {repeat}")
            if cap==high and (repeat["rgb_sha256"]!=ref["rgb_sha256"] or repeat["latent_sha256"]!=ref["latent_sha256"]):
                raise RuntimeError("Confirmation output differs")
        bounds[method]=dict(low=low,high=high,resident_budget_mib=budget)
        (work/"summary.json").write_text(json.dumps(dict(bounds=bounds,runs=all_runs),indent=2))
    print(bounds)
    publish(work)


if __name__=="__main__":
    main()
