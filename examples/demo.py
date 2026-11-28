import argparse
import tempfile
from pathlib import Path

import torch
from torch import nn

from layerrelay.streaming import StreamingModel, write_layer
from layerrelay.budget import parse_budget


class ResidualBlock(nn.Module):
    def __init__(self, width, inner):
        super().__init__()
        self.up = nn.Linear(width, inner)
        self.down = nn.Linear(inner, width)

    def forward(self, x):
        return x + self.down(torch.relu(self.up(x))) * 0.1


def main():
    parser = argparse.ArgumentParser(description="Stream variable-sized residual blocks")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=18)
    pool = parser.add_mutually_exclusive_group()
    pool.add_argument("--pool", type=parse_budget, help="Weight pool limit, e.g. auto, 512MB or 1GiB")
    pool.add_argument("--pool-mib", type=float, default=6, help="Weight pool limit in MiB (default: 6)")
    parser.add_argument("--verify", action="store_true", help="Also allocate a resident reference model")
    parser.add_argument("--pool-policy", choices=("packed", "nodes"), default="packed")
    parser.add_argument("--host-pool", type=parse_budget, help="Limit the host weight staging buffers")
    parser.add_argument("--reader-workers", type=int, help="Maximum number of concurrent host readers")
    args = parser.parse_args()
    if min(args.width, args.layers, args.pool_mib) <= 0:
        parser.error("width, layers and pool-mib must be positive")
    budget = args.pool if args.pool is not None else int(args.pool_mib * 2**20)
    if budget == "auto" and args.device != "cuda":
        parser.error("--pool auto requires --device cuda")
    torch.manual_seed(7)
    device = torch.device(args.device)
    input_layer = nn.Linear(args.width, args.width)
    output_layer = nn.Linear(args.width, 8)
    templates, paths, reference = [], [], []
    models = Path(__file__).resolve().parents[1] / "models"
    models.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models) as directory, torch.inference_mode():
        for i in range(args.layers):
            inner = args.width * (1 + i % 3)
            layer = ResidualBlock(args.width, inner)
            path = Path(directory) / f"{i}.weights"
            write_layer(path, layer)
            if args.verify:
                reference.append(layer.to(device).eval())
            del layer
            with torch.device("meta"):
                templates.append(ResidualBlock(args.width, inner))
            paths.append(path)
        runner = StreamingModel(input_layer, output_layer, templates, paths,
                                budget, device, pool_policy=args.pool_policy, reader_workers=args.reader_workers,
                                host_budget=args.host_pool)
        plan = runner.plan
        print(f"{runner.pool_budget_bytes:,} byte pool limit; "
              f"{sum(size for _, size in runner.layouts):,} intermediate weight bytes; "
              f"{plan.slots} x {plan.slot_bytes:,} pool bytes; {len(plan.groups)} weight groups")
        pointer = runner.pool.data_ptr()
        print(f"Host weight staging: {runner.host.numel():,} bytes")
        if runner.node_slots is not None:
            print(f"Retained block indices: {sorted(runner.node_slots)}; "
                  f"streaming nodes: {plan.slots - len(runner.node_slots)}")
        for batch in (1, 4):
            x = torch.randn(batch, args.width, device=device)
            result = runner(x)
            if args.verify:
                expected = runner.input(x)
                for layer in reference:
                    expected = layer(expected)
                expected = runner.output(expected)
                torch.testing.assert_close(result, expected)
                print(f"batch={batch}, max absolute error={(result - expected).abs().max().item():g}")
            else:
                print(f"batch={batch}, output shape={tuple(result.shape)}")
            assert runner.pool.data_ptr() == pointer


if __name__ == "__main__":
    main()
