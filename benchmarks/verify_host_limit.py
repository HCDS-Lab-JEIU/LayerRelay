"""Windows CPU-only check: stream weights that exceed the process's remaining commit limit."""
import ctypes
import json
from ctypes import wintypes
from pathlib import Path
import tempfile

import psutil
import torch
from torch import nn

from layerrelay import StreamingModel, write_layer


def limit_current_process(limit):
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, Windows SDK winnt.h.
    size = ctypes.c_size_t
    class Basic(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                    ("flags", wintypes.DWORD), ("min_ws", size), ("max_ws", size),
                    ("processes", wintypes.DWORD), ("affinity", size),
                    ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("process_limit", size),
                    ("job_limit", size), ("peak_process", size), ("peak_job", size)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    handle = wintypes.HANDLE(job)
    info = Extended()
    info.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.process_limit = limit
    if not kernel.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel.AssignProcessToJobObject(handle, wintypes.HANDLE(-1)):
        raise ctypes.WinError(ctypes.get_last_error())
    # Keep the job handle open until this short-lived benchmark process exits.


def main():
    mib = 2**20
    torch.set_num_threads(1)
    width, count = 2048, 8
    model_bytes = width * width * 4 * count
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        paths, templates = [], []
        for i in range(count):
            block = nn.Linear(width, width, bias=False)
            block.weight.fill_(1 / width)
            path = Path(tmp) / f"{i}.weights"
            write_layer(path, block)
            templates.append(block.to("meta"))
            paths.append(path)
        baseline = psutil.Process().memory_info().private
        ceiling = baseline + 64 * mib
        limit_current_process(ceiling)
        try:
            allocation = bytearray(model_bytes)
        except MemoryError:
            pass
        else:
            del allocation
            raise AssertionError("Full private weight allocation unexpectedly succeeded")
        runner = StreamingModel(nn.Identity(), nn.Identity(), templates, paths,
                                16 * mib, "cpu", host_budget=mib)
        x = torch.ones(1, width)
        error = (runner(x) - x).abs().max().item()
        if error != 0 or runner.last_transfer_bytes != model_bytes:
            raise AssertionError("Streamed output or weight byte count mismatch")
        print(json.dumps(dict(weight_mib=model_bytes / mib, private_limit_mib=ceiling / mib,
                              extra_private_mib=64, full_allocation_failed=True,
                              cpu_execution_pool_mib=16, host_staging_mib=runner.host.numel() / mib,
                              max_abs_output_error=error), indent=2))


if __name__ == "__main__":
    main()
