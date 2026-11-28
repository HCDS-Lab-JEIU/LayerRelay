"""Benchmark the local LTX-Video T5-XXL encoder using the streaming weight pool."""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import pynvml
import torch
from torch import nn
from transformers import T5Config
from transformers.models.t5.modeling_t5 import T5Block, T5LayerNorm

from layerrelay.streaming import StreamingModel, layout
from layerrelay.budget import parse_budget
from .benchmark_paths import LTX

WEIGHTS = LTX / "models/text_encoders/t5xxl_fp16.safetensors"
MIB = 2**20


class Block(T5Block):
    def forward(self, state):
        hidden, bias = state if isinstance(state, tuple) else (state, None)
        hidden, bias, _ = super().forward(hidden, position_bias=bias)
        return hidden, bias


class FinalNorm(T5LayerNorm):
    def forward(self, state):
        return super().forward(state[0])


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


def make_reader(blocks):
    with WEIGHTS.open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        base = f.tell()
    spans = []
    for i, block in enumerate(blocks):
        spans.append([])
        for name, tensor, dest in layout(block)[0]:
            item = header[f"encoder.block.{i}.{name}"]
            start, end = item["data_offsets"]
            if (item["dtype"] != "F16" or item["shape"] != list(tensor.shape)
                    or end - start != tensor.numel() * tensor.element_size()):
                raise ValueError(f"Incompatible tensor in block {i}: {name}")
            spans[i].append((base + start, dest, end - start))

    def read_layer(i, target):
        with WEIGHTS.open("rb", buffering=0) as f:
            for source, dest, size in spans[i]:
                f.seek(source)
                if f.readinto(target[dest:dest + size]) != size:
                    raise EOFError(f"Incomplete tensor at {source}")

    return read_layer


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="A small red fox walks through a snowy pine forest at sunrise.")
    pool = parser.add_mutually_exclusive_group()
    pool.add_argument("--pool-mib", type=int, default=768)
    pool.add_argument("--pool", type=parse_budget, help="Intermediate weight budget, e.g. 1GB")
    parser.add_argument("--report", type=Path, help="Write per-call measurements to JSON")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Save the final embedding and token IDs")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    sys.path.append(str(LTX / ".deps"))
    import sentencepiece as spm

    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    def used_mib():
        return pynvml.nvmlDeviceGetMemoryInfo(gpu).used / MIB

    baseline = used_mib()
    started = perf_counter()
    tokens = spm.SentencePieceProcessor(model_file=str(WEIGHTS.with_name("spiece.model")))
    ids = torch.tensor([tokens.encode(args.prompt) + [tokens.eos_id()]])
    config = T5Config(vocab_size=32128, d_model=4096, d_kv=64, d_ff=10240, num_layers=24,
                      num_heads=64, feed_forward_proj="gated-gelu", is_decoder=False)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        embedding = nn.Embedding(config.vocab_size, config.d_model)
        norm = FinalNorm(config.d_model, config.layer_norm_epsilon)
        blocks = [Block(config, has_relative_attention_bias=i == 0, layer_idx=i).half()
                  for i in range(config.num_layers)]
    with WEIGHTS.open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        base = f.tell()
        for module, key in ((embedding, "encoder.embed_tokens.weight"),
                            (norm, "encoder.final_layer_norm.weight")):
            module.load_state_dict({"weight": load_tensor(f, header, base, key)}, assign=True)
    runner = StreamingModel(embedding, norm, blocks, [WEIGHTS] * len(blocks),
                            args.pool or args.pool_mib * MIB, read_layer=make_reader(blocks))
    setup = perf_counter() - started
    rows = []
    print(f"setup_s={setup:.3f} gpu={torch.cuda.get_device_name()} "
          f"baseline_device_mib={baseline:.1f} tokens={ids.numel()} "
          f"slots={runner.plan.slots} slot_mib={runner.plan.slot_bytes/MIB:.3f} "
          f"groups={len(runner.plan.groups)}", flush=True)
    previous = None
    for run in range(args.runs):
        samples = [used_mib()]
        stop = Event()
        def sample():
            while not stop.wait(0.05):
                samples.append(used_mib())
        monitor = Thread(target=sample)
        monitor.start()
        torch.cuda.reset_peak_memory_stats()
        try:
            started = perf_counter()
            output = runner(ids)
            seconds = perf_counter() - started
            samples.append(used_mib())
        finally:
            stop.set()
            monitor.join()
        allocated = torch.cuda.max_memory_allocated() / MIB
        reserved = torch.cuda.max_memory_reserved() / MIB
        cpu = output.cpu()
        del output
        if not torch.isfinite(cpu).all() or cpu.abs().max() == 0:
            raise ValueError("Invalid encoder output")
        if previous is not None:
            torch.testing.assert_close(cpu, previous, atol=0, rtol=0)
        previous = cpu
        rows.append(dict(seconds=seconds, peak_allocated_mib=allocated, peak_reserved_mib=reserved,
                         sampled_device_peak_mib=max(samples), transferred_bytes=runner.last_transfer_bytes))
        print(f"run={run+1} seconds={seconds:.3f} allocated_mib={allocated:.1f} "
              f"reserved_mib={reserved:.1f} device_sampled_peak_mib={max(samples):.1f}", flush=True)
    print(f"shape={tuple(cpu.shape)} dtype={cpu.dtype} sha256={hashlib.sha256(cpu.numpy().tobytes()).hexdigest()}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"prompt": args.prompt, "input_ids": ids, "last_hidden_state": cpu}, args.output)
    if args.report:
        weights = sum(p.numel() * p.element_size() for module in (embedding, *blocks, norm)
                      for p in module.parameters())
        report = dict(gpu=torch.cuda.get_device_name(), device_bytes=torch.cuda.get_device_properties(0).total_memory,
                      model_weight_bytes=weights, blocks=len(blocks), prompt=args.prompt, tokens=ids.numel(),
                      shape=list(cpu.shape), dtype=str(cpu.dtype), pool_budget_bytes=runner.pool_budget_bytes,
                      pool_bytes=runner.pool.numel(), slots=runner.plan.slots, setup_seconds=setup,
                      baseline_device_mib=baseline, calls=rows, sha256=hashlib.sha256(cpu.numpy().tobytes()).hexdigest())
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
