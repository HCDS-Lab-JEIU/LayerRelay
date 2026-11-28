"""Inference for ordered tensor-to-tensor modules with disk-backed weights."""
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
from threading import Lock

import torch
from torch import nn
from torch.func import functional_call

from .budget import parse_budget
from .execution_profile import block_call_counts
from .scheduler import assign_slots, preferred_group, schedule, schedule_nodes


def layout(module):
    # Include nonpersistent buffers used by forward. Tied names are handled by
    # functional_call's default tie_weights behavior.
    fields = []
    size = 0
    for name, tensor in (*module.named_parameters(), *module.named_buffers()):
        if tensor.layout != torch.strided or tensor.is_quantized:
            raise ValueError(f"{name}: expected a dense, unquantized tensor")
        size = (size + 15) // 16 * 16
        fields.append((name, tensor, size))
        size += tensor.numel() * tensor.element_size()
    return fields, max(16, (size + 15) // 16 * 16)


def signature(fields):
    return [[name, str(t.dtype), list(t.shape)] for name, t, _ in fields]


def write_layer(path, module):
    """Export one layer atomically. The caller may discard it immediately."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields, size = layout(module)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        with temporary.open("wb") as f:
            header = json.dumps(signature(fields)).encode() + b"\n"
            f.write(header)
            for _, tensor, offset in fields:
                f.seek(len(header) + offset)
                raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
                f.write(memoryview(raw.numpy()))
            f.truncate(len(header) + size)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class StreamingModel:
    """Reusable synchronous inference runner. A slot owns GPU and pinned storage."""

    def __init__(self, input_layer, output_layer, layers, paths, budget, device="cuda",
                 *, read_layer=None, retain_weights=True, reuse_counts=None,
                 execution_model=None, concrete_args=None, pool_policy="packed", reader_workers=None,
                 host_budget=None):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Expected cpu or cuda")
        if self.cuda and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.layers = list(layers)
        self.paths = list(map(Path, paths))
        self.read_layer = read_layer or self._read_shard
        if len(self.paths) != len(self.layers):
            raise ValueError("Expected one shard path per layer")
        self.layouts = []
        for module in self.layers:
            module.eval()
            fields, size = layout(module)
            if any(t.device.type != "meta" for _, t, _ in fields):
                raise ValueError("Build intermediate module templates on the meta device")
            self.layouts.append((fields, size))
        sizes = [size for _, size in self.layouts]
        budget = parse_budget(budget)
        if budget == "auto" and not self.cuda:
            raise ValueError("Automatic sizing uses CUDA free memory; choose a fixed size for CPU")
        self.expected_calls = None
        if execution_model is not None:
            if reuse_counts is not None:
                raise ValueError("Choose either execution_model or explicit reuse_counts")
            self.expected_calls = block_call_counts(execution_model, self.layers,
                                                    concrete_args=concrete_args)
            reuse_counts = tuple(max(0, n - 1) for n in self.expected_calls)
        elif concrete_args is not None:
            raise ValueError("concrete_args requires an execution_model")
        if budget == "auto":
            self.input = input_layer.to(self.device).eval()
            self.output = output_layer.to(self.device).eval()
            free, _ = torch.cuda.mem_get_info(self.device)
            self.pool_budget_bytes = free // 2
        else:
            self.pool_budget_bytes = budget
        if pool_policy not in ("packed", "nodes"):
            raise ValueError("pool_policy must be 'packed' or 'nodes'")
        self.node_slots = None
        if pool_policy == "nodes":
            self.plan, retained = schedule_nodes(sizes, self.pool_budget_bytes, reuse_counts, retain_weights)
            self.node_slots = {group: slot for slot, group in enumerate(retained)}
        else:
            self.plan = schedule(sizes, self.pool_budget_bytes)
        if reader_workers is None:
            reader_workers = 2 if pool_policy == "nodes" else 1
        if not isinstance(reader_workers, int) or reader_workers < 1:
            raise ValueError("reader_workers must be a positive integer")
        self.reader_workers = min(reader_workers, self.plan.slots)
        self.preferred = preferred_group(self.plan.groups, sizes, reuse_counts)
        self.reuse_declared = (any(n > 1 for n in self.expected_calls)
                               if self.expected_calls is not None else reuse_counts is not None)
        self.retain_weights = retain_weights
        self.contents = [None] * self.plan.slots
        self.last_transfer_bytes = 0
        if budget != "auto":
            self.input = input_layer.to(self.device).eval()
            self.output = output_layer.to(self.device).eval()
        self.pool = torch.empty((self.plan.slots, self.plan.slot_bytes),
                                device=self.device, dtype=torch.uint8)
        staging_slots = self.plan.slots if self.node_slots is None else min(self.plan.slots, self.reader_workers + 1)
        width = self.plan.slot_bytes
        if host_budget is not None:
            limit = parse_budget(host_budget)
            if limit == "auto":
                import psutil
                limit = max(1, psutil.virtual_memory().available // 8)
            staging_slots = min(staging_slots, limit)
            width = min(width, limit // staging_slots)
        self.chunked = width < self.plan.slot_bytes
        if self.chunked and read_layer is not None:
            raise ValueError("Sub-slot host buffers require a file-backed shard reader")
        self.host = torch.empty((staging_slots, width), dtype=torch.uint8, pin_memory=self.cuda, device="cpu")
        self.lock = Lock()
        if self.cuda:
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
            self.ready = [torch.cuda.Event() for _ in range(self.plan.slots)]
            self.done = [torch.cuda.Event() for _ in range(self.plan.slots)]
            # Endpoints may have just been moved on the constructing stream.
            torch.cuda.current_stream(self.device).synchronize()

    def _read_shard(self, i, target):
        fields, size = self.layouts[i]
        with self.paths[i].open("rb") as f:
            if json.loads(f.readline()) != signature(fields):
                raise ValueError(f"Layer schema mismatch: {self.paths[i]}")
            if f.readinto(target) != size:
                raise EOFError(f"Incomplete layer: {self.paths[i]}")

    def _read(self, group, slot, reuse):
        if self.cuda and reuse:
            self.ready[slot].synchronize()  # DMA has released the pinned bytes
        target = memoryview(self.host[slot].numpy())
        offset = 0
        for i in range(*group):
            _, size = self.layouts[i]
            self.read_layer(i, target[offset:offset + size])
            offset += size
        return offset

    def _file_chunks(self, group):
        width = self.host.shape[1]
        for i in range(*group):
            fields, size = self.layouts[i]
            with self.paths[i].open("rb") as source:
                if json.loads(source.readline()) != signature(fields):
                    raise ValueError(f"Layer schema mismatch: {self.paths[i]}")
                base = source.tell()
            for offset in range(0, size, width):
                yield self.paths[i], base + offset, min(width, size - offset)

    def _read_chunk(self, chunk, staging):
        path, position, length = chunk
        if self.cuda:
            self.ready[staging].synchronize()
        target = memoryview(self.host[staging, :length].numpy())
        with path.open("rb", buffering=0) as source:
            source.seek(position)
            if source.readinto(target) != length:
                raise EOFError(f"Incomplete layer: {path}")
        return length

    def _copy_file_group(self, group, gpu_slot, compute, reader):
        """Bound outstanding reads by the number of reusable host buffers."""
        if self.read_layer != self._read_shard:
            raise ValueError("Sub-slot host buffers require a file-backed shard reader")
        chunks = iter(self._file_chunks(group))
        pending = deque()
        for staging in range(len(self.host)):
            chunk = next(chunks, None)
            if chunk is None:
                break
            pending.append((staging, reader.submit(self._read_chunk, chunk, staging)))
        if self.cuda:
            self.copy_stream.wait_event(self.done[gpu_slot])
        offset = 0
        while pending:
            staging, result = pending.popleft()
            length = result.result()
            dest = self.pool[gpu_slot, offset:offset + length]
            buf = self.host[staging, :length]
            if self.cuda:
                with torch.cuda.stream(self.copy_stream):
                    dest.copy_(buf, non_blocking=True)
                    self.ready[staging].record(self.copy_stream)
            else:
                dest.copy_(buf)
            offset += length
            chunk = next(chunks, None)
            if chunk is not None:
                pending.append((staging, reader.submit(self._read_chunk, chunk, staging)))
        if self.cuda:
            compute.wait_stream(self.copy_stream)
        return offset

    @torch.inference_mode()
    def __call__(self, inputs, **block_kwargs):
        with self.lock, ThreadPoolExecutor(max_workers=self.reader_workers) as reader:
            groups, slots = self.plan.groups, self.plan.slots
            retain = self.retain_weights and (self.reuse_declared or
                                               any(g is not None for g in self.contents))
            if self.node_slots is None:
                steps, contents = assign_slots(groups, self.contents, self.preferred, retain)
            else:
                available = deque(range(len(self.node_slots), slots))
                contents = list(self.contents)
                steps = []
                for i in range(len(groups)):
                    slot = self.node_slots.get(i)
                    steps.append((slot, slot is None or contents[slot] != i))
            staging_slots = len(self.host)
            misses = [] if self.chunked else [i for i, (_, load) in enumerate(steps) if load]
            pending = [reader.submit(self._read, groups[i], s, False)
                       for s, i in enumerate(misses[:staging_slots])]
            miss = 0
            self.last_transfer_bytes = 0
            # Commit tags only after success. A partial pass may overwrite any slot.
            self.contents = [None] * slots
            compute = torch.cuda.current_stream(self.device) if self.cuda else None
            try:
                hidden = self.input(inputs.to(self.device))
                for index, group in enumerate(groups):
                    slot, load = steps[index]
                    streaming_node = slot is None
                    if streaming_node:
                        slot = available.popleft()
                    contents[slot] = index
                    if load and self.chunked:
                        self.last_transfer_bytes += self._copy_file_group(group, slot, compute, reader)
                    elif load:
                        staging = miss % staging_slots
                        used = pending[staging].result()
                        if self.cuda:
                            with torch.cuda.stream(self.copy_stream):
                                self.copy_stream.wait_event(self.done[slot])
                                self.pool[slot, :used].copy_(self.host[staging, :used], non_blocking=True)
                                self.ready[staging].record(self.copy_stream)
                            compute.wait_event(self.ready[staging])
                        else:
                            self.pool[slot, :used].copy_(self.host[staging, :used])
                        self.last_transfer_bytes += used
                        if miss + staging_slots < len(misses):
                            next_group = groups[misses[miss + staging_slots]]
                            pending[staging] = reader.submit(self._read, next_group, staging, True)
                        miss += 1
                    offset = 0
                    for i in range(*group):
                        fields, size = self.layouts[i]
                        state = {}
                        for name, tensor, relative in fields:
                            start = offset + relative
                            length = tensor.numel() * tensor.element_size()
                            state[name] = self.pool[slot, start:start + length].view(
                                tensor.dtype).reshape(tensor.shape)
                        hidden = functional_call(self.layers[i], state, (hidden,), block_kwargs, strict=True)
                        offset += size
                    if self.cuda:
                        self.done[slot].record(compute)
                    if streaming_node:
                        # The ID can circulate now. The copy stream waits on done before overwrite.
                        available.append(slot)
                result = self.output(hidden)
            finally:
                if self.cuda:
                    self.copy_stream.synchronize()
                    compute.synchronize()
            self.contents = contents
            return result

    def invalidate_weights(self):
        """Force the next call to reload intermediate weights after a source update."""
        with self.lock:
            self.contents = [None] * self.plan.slots
