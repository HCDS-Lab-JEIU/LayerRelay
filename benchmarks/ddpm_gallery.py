"""Capture each DDPM backend's own input and intermediate images at the published settings."""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from .compare_ddpm import configure
from .match_ddpm import configure_candidate
from .verify_vision import generate_ddpm, load_ddpm

BASE = Path("benchmarks/results/ddpm/matched")
STEPS = [0, 1, 10, 25, 50]
LABELS = {"relay-retain": "LayerRelay · 블록 유지", "resident": "전체 GPU 상주",
          "diffusers-prefetch": "Diffusers · 선행 전송", "diffusers-block": "Diffusers · 동기 전송",
          "accelerate-cpu": "Accelerate · CPU", "accelerate-disk": "Accelerate · 디스크",
          "mmgp-mixed": "MMGP · 부분 상주", "relay-reload": "LayerRelay · 매번 로드",
          "diffusers-prefetch-native": "Diffusers · 기본 그룹", "mmgp": "MMGP · 기본 예산",
          "tensorrt": "TensorRT · 최대 스트리밍"}


@torch.inference_mode()
def capture(args, directory):
    from diffusers import DDPMScheduler
    label = args.method
    method = label.removesuffix("-native")
    config = json.loads((BASE / "matched-results.json").read_text())["results"][label]["trials"][0]
    model = load_ddpm(args.checkpoint)
    if config["selected_settings"] is not None:
        predict, _ = configure_candidate(model, method, directory, config["selected_settings"])
    elif method == "tensorrt":
        from .ddpm_tensorrt import build_ddpm_engine
        predict = build_ddpm_engine(model, directory, track_allocations=True)
    else:
        predict, _ = configure(model, method, directory, 64)
    scheduler = DDPMScheduler.from_pretrained(args.checkpoint, local_files_only=True)
    first = []
    def forward(x, t):
        if not first:
            first.append(x.detach().cpu().clone())
        return predict(x, t)
    trajectory = generate_ddpm(forward, scheduler)
    ref_file = args.work / "reference.pt"
    if label == "resident":
        torch.save((first[0], trajectory), ref_file)
    noise, reference = torch.load(ref_file, weights_only=True, map_location="cpu")
    assert torch.equal(noise, first[0])
    torch.testing.assert_close(trajectory, reference, rtol=1e-5, atol=1e-5)
    row = dict(all_50_max_abs_error=(trajectory-reference).abs().max().item(), frames={})
    def rgb(t):
        return ((t[0].permute(1, 2, 0).clamp(-1, 1)+1)*127.5).round().byte()
    for step in STEPS:
        tensor = first[0] if step == 0 else trajectory[step-1]
        pixels = rgb(tensor)
        ref = rgb(noise if step == 0 else reference[step-1])
        data = pixels.numpy()
        row["frames"][step] = dict(rgb8_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
                                   unequal_rgb_values=int((pixels != ref).sum()))
        Image.fromarray(data).save(args.work / f"{label}-{step}.png")
    assert row["frames"][50]["rgb8_sha256"] == config["sha256_rgb8"]
    (args.work / f"{label}.json").write_text(json.dumps(row, indent=2))


def compose(args):
    font = ImageFont.truetype(args.font, 17)
    for filename, labels in (("layerrelay", ["relay-retain"]), ("other-methods", list(LABELS)[1:])):
        canvas = Image.new("RGB", (924, 45+len(labels)*110), "white")
        draw = ImageDraw.Draw(canvas)
        for i, title in enumerate(["입력 노이즈", "1 / 50", "10 / 50", "25 / 50", "출력 · 50 / 50"]):
            draw.text((306+i*135,21), title, font=font, fill="#283743", anchor="mm")
        for j, label in enumerate(labels):
            y = 45+j*110
            draw.text((9,y+47), LABELS[label], font=font, fill="#105d52" if label=="relay-retain" else "#283743", anchor="lm")
            for i, step in enumerate(STEPS):
                tile = Image.open(args.work / f"{label}-{step}.png")
                canvas.paste(tile.resize((96,96),Image.Resampling.NEAREST),(258+i*135,y))
        canvas.save(BASE / f"gallery-{filename}.png")
    rows = {k:json.loads((args.work/f"{k}.json").read_text()) for k in LABELS}
    (BASE / "gallery-verification.json").write_text(json.dumps(rows, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=LABELS)
    p.add_argument("--checkpoint", type=Path, default=Path("models/ddpm-cifar10-32"))
    p.add_argument("--work", type=Path, default=Path(".cache/ddpm-gallery"))
    p.add_argument("--font", default="C:/Windows/Fonts/malgun.ttf")
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.method:
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory(dir=args.work) as tmp, torch.cuda.stream(torch.cuda.Stream()):
            capture(args, Path(tmp))
    else:
        for label in ["resident", *(k for k in LABELS if k != "resident")]:
            subprocess.run([sys.executable, "-m", "benchmarks.ddpm_gallery", *sys.argv[1:], "--method", label], check=True)
        compose(args)


if __name__ == "__main__":
    main()
