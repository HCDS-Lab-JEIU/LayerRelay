"""TensorRT 10 weight-streaming adapter for the fixed CIFAR-10 U-Net shape."""
import os

import torch


def build_ddpm_engine(model, directory, *, track_allocations=False):
    from importlib.util import find_spec
    from pathlib import Path

    if os.name == "nt":
        libs = find_spec("tensorrt_libs")
        if libs:
            libdir = Path(libs.origin).parent
            os.environ["PATH"] = str(libdir) + os.pathsep + os.environ["PATH"]
    import tensorrt_bindings as trt

    class Denoiser(torch.nn.Module):
        def __init__(self, unet):
            super().__init__()
            self.unet = unet

        def forward(self, sample, timestep):
            return self.unet(sample, timestep, return_dict=False)[0]

    onnx = directory / "ddpm.onnx"
    torch.onnx.export(Denoiser(model).eval(), (torch.zeros(1, 3, 32, 32), torch.tensor(500)),
                      str(onnx), input_names=["sample", "timestep"], output_names=["noise"],
                      opset_version=17, dynamo=False)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, logger)
    if not parser.parse_from_file(str(onnx)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.WEIGHT_STREAMING)
    config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 1
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 384 * 2**20)
    serialized = builder.build_serialized_network(net, config)
    if serialized is None:
        raise RuntimeError("TensorRT could not build the strongly typed DDPM engine")
    runtime = trt.Runtime(logger)
    if track_allocations:
        # Route TensorRT inference allocations through the same allocator whose
        # peak is measured for the PyTorch runtimes. Compilation stays separate.
        class RuntimeAllocator(trt.IGpuAllocator):
            def __init__(self):
                super().__init__()
                self.buffers = {}

            def allocate_async(self, size, alignment, flags, stream):
                if not size:
                    return 0
                alignment = max(alignment, 1)
                padding = alignment - 1 if alignment > 512 else 0
                buf = torch.empty(size + padding, device="cuda", dtype=torch.uint8)
                ptr = (buf.data_ptr() + alignment - 1) // alignment * alignment
                self.buffers[ptr] = buf
                return ptr

            def allocate(self, size, alignment, flags):
                return self.allocate_async(size, alignment, flags, 0)

            def deallocate_async(self, ptr, stream):
                buf = self.buffers.pop(ptr, None)
                if buf is not None:
                    buf.record_stream(torch.cuda.ExternalStream(stream) if stream else torch.cuda.default_stream())
                return True

            def deallocate(self, ptr):
                torch.cuda.synchronize()
                return self.deallocate_async(ptr, 0)

            def reallocate(self, address, alignment, new_size):
                # Report unsupported in-place growth to TensorRT.
                return 0

        allocator = RuntimeAllocator()
        runtime.gpu_allocator = allocator
    engine = runtime.deserialize_cuda_engine(serialized)
    if not engine.streamable_weights_size:
        raise RuntimeError("Engine has zero streamable weight bytes")
    engine.weight_streaming_budget_v2 = 0  # Stream every eligible weight.
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Could not allocate the TensorRT execution context")

    def predict(sample, timestep):
        result = torch.empty_like(sample)
        for name, tensor in (("sample", sample), ("timestep", timestep), ("noise", result)):
            if not context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError(f"TensorRT rejected {name}")
        if not context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return result

    predict.metadata = dict(streamable_weight_bytes=engine.streamable_weights_size,
                            retained_streamable_weight_bytes=engine.weight_streaming_budget_v2,
                            context_device_bytes=engine.device_memory_size_v2)
    predict.resources = (logger, runtime, engine)
    if track_allocations:
        predict.resources += (allocator,)
        predict.metadata["runtime_allocator_live_bytes"] = sum(buf.numel() for buf in allocator.buffers.values())
        if not predict.metadata["runtime_allocator_live_bytes"]:
            raise RuntimeError("TensorRT reported no live allocations through the instrumented allocator")
    return predict
