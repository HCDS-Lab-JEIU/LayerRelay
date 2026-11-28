"""Resident vs streamed latency for the same 2.04 GiB slice of pretrained T5."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from transformers import T5Config

from .benchmark_paths import EMBEDDING
from .benchmark_t5 import Block, FinalNorm, MIB, WEIGHTS, make_reader
from layerrelay.streaming import StreamingModel


def load_tensor(file, header, base, key):
    info = header[key]
    if info["dtype"] != "F16":
        raise ValueError(f"Expected FP16 weights for {key}")
    tensor = torch.empty(info["shape"], dtype=torch.float16)
    start, end = info["data_offsets"]
    file.seek(base + start)
    if file.readinto(memoryview(tensor.numpy()).cast("B")) != end - start:
        raise EOFError(key)
    return tensor


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("resident", "stream"))
    parser.add_argument("--runs", type=int, default=11)
    parser.add_argument("--max-batch", type=int, default=1,
                        help="Sweep every batch size up to this value, stopping on CUDA OOM")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pool", help="Streaming weight-pool budget (e.g. 512MB, 2GB, auto). "
                        "Overrides the default 768 MiB pool and 1 GiB process cap.")
    parser.add_argument("--reload-weights", action="store_true",
                        help="Disable cross-call weight reuse for a streaming baseline")
    parser.add_argument("--prime-file-cache", action="store_true",
                        help="Read this model slice before timing weight loading")
    args = parser.parse_args()
    if min(args.runs, args.max_batch) < 1:
        parser.error("--runs and --max-batch must be positive")
    if args.mode == "resident" and args.pool is not None:
        parser.error("--pool applies only to stream mode")
    if args.mode == "stream" and args.pool is None:
        torch.cuda.set_per_process_memory_fraction(1024 * MIB / torch.cuda.get_device_properties(0).total_memory)
    sample = torch.load(EMBEDDING, weights_only=True)
    ids = sample["input_ids"]
    config = T5Config(vocab_size=32128, d_model=4096, d_kv=64, d_ff=10240,
                      num_layers=5, num_heads=64, feed_forward_proj="gated-gelu", is_decoder=False)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        embedding = nn.Embedding(config.vocab_size, config.d_model).half()
        norm = FinalNorm(config.d_model, config.layer_norm_epsilon).half()
        blocks = [Block(config, has_relative_attention_bias=i == 0, layer_idx=i).half()
                  for i in range(config.num_layers)]
    weight_bytes = sum(p.numel() * p.element_size() for module in [embedding, *blocks, norm]
                       for p in module.parameters())
    if args.prime_file_cache:
        with WEIGHTS.open("rb") as f:
            entries = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            base = f.tell()
            keys = ["encoder.embed_tokens.weight", "encoder.final_layer_norm.weight"]
            keys.extend(f"encoder.block.{i}.{k}" for i, module in enumerate(blocks)
                        for k in module.state_dict())
            buffer = memoryview(bytearray(8 * MIB))
            for start, end in sorted(entries[k]["data_offsets"] for k in keys):
                f.seek(base + start)
                while start < end:
                    count = f.readinto(buffer[:min(len(buffer), end - start)])
                    if not count:
                        raise EOFError(WEIGHTS)
                    start += count
    torch.cuda.synchronize()
    load_start = perf_counter()
    with WEIGHTS.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        base = f.tell()
        for module, key in ((embedding, "encoder.embed_tokens.weight"),
                            (norm, "encoder.final_layer_norm.weight")):
            module.load_state_dict({"weight": load_tensor(f, header, base, key)}, assign=True)
        if args.mode == "resident":
            for i, module in enumerate(blocks):
                state = {k: load_tensor(f, header, base, f"encoder.block.{i}.{k}").cuda()
                         for k in module.state_dict()}
                module.load_state_dict(state, assign=True)
    if args.mode == "stream":
        runner = StreamingModel(embedding, norm, blocks, [WEIGHTS] * len(blocks),
                                args.pool or 768 * MIB, read_layer=make_reader(blocks),
                                retain_weights=not args.reload_weights)
    else:
        model = nn.Sequential(embedding, *blocks, norm).cuda().eval()
        def runner(inputs):
            return model(inputs.cuda())

    torch.cuda.synchronize()
    load_ms = (perf_counter() - load_start) * 1000
    reports = []
    for batch in range(1, args.max_batch + 1):
        torch.cuda.empty_cache()
        try:
            report = measure(runner, ids.repeat(batch, 1), args.runs, args.mode, weight_bytes)
            if args.mode == "stream":
                report.update(pool_setting=args.pool or "768MiB", pool_budget_bytes=runner.pool_budget_bytes,
                              pool_bytes=runner.pool.numel(), slots=runner.plan.slots,
                              process_cap_mib=1024 if args.pool is None else None)
                if args.pool is None:
                    assert report["peak_reserved_mib"] <= 1024
            if batch == 1:
                report.update(load_ms=load_ms, first_result_ms=load_ms + report["first_call_ms"],
                              primed_file_cache=args.prime_file_cache)
        except torch.OutOfMemoryError as exc:
            report = dict(mode=args.mode, batch=batch, status="oom", detail=str(exc))
        reports.append(report)
        print(json.dumps(report), flush=True)
        if args.output:
            data = reports if args.max_batch > 1 else report
            args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")
        if report.get("status") == "oom":
            break


def measure(runner, ids, runs, mode, weight_bytes):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    transfers = []
    for i in range(2 + runs):
        start = perf_counter()
        result = runner(ids)
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        if mode == "stream":
            transfers.append(runner.last_transfer_bytes)
        times.append(elapsed)
        final = result.cpu()
        del result
    assert torch.isfinite(final).all() and final.abs().max() > 0
    steady = times[2:]
    report = dict(mode=mode, gpu=torch.cuda.get_device_name(), batch=len(ids), tokens=ids.numel(),
                  weights_mib=weight_bytes/MIB, times_ms=steady, median_ms=statistics.median(steady),
                  first_call_ms=times[0], second_call_ms=times[1],
                  tokens_per_second=ids.numel()*1000/statistics.median(steady),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/MIB,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/MIB,
                  output_sha256=hashlib.sha256(final.numpy().tobytes()).hexdigest())
    if mode == "stream":
        report.update(retain_weights=runner.retain_weights, transfer_bytes_by_call=transfers)
    return report


if __name__ == "__main__":
    main()
