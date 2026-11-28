"""Generate SDXL-Turbo images from its original FP32 safetensors under Windows RAM limits."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import struct
import time

from .verify_host_limit import limit_current_process
import torch
from torch import nn
from PIL import Image
import psutil

from layerrelay import StreamingModel
from .compare_sd15 import ConditionalStage, PROMPT, decode
from .verify_vision import Stem, FinalImage

MIB = 2**20
REVISION = "71153311d3dbb46851df1931d3ca6e939de83304"


class Weights:
    """Index the original file without mapping the entire checkpoint into private commit."""
    def __init__(self, path):
        self.path = path
        with path.open("rb") as f:
            length, = struct.unpack("<Q", f.read(8))
            self.index = json.loads(f.read(length))
            self.base = f.tell()
        self.index.pop("__metadata__", None)
        if any(v["dtype"] != "F32" for v in self.index.values()):
            raise ValueError("Expected FP32 U-Net")

    def bounds(self, name, tensor):
        value = self.index[name]
        start, end = value["data_offsets"]
        if value["shape"] != list(tensor.shape) or end-start != tensor.numel()*4:
            raise ValueError(name)
        return self.base+start, end-start

    def materialize(self, module, prefix, device):
        state = {}
        for key, template in module.state_dict().items():
            offset, size = self.bounds(f"{prefix}.{key}", template)
            if device == "mapped":
                import numpy as np
                # Read-only storage shared with the Windows file cache; inference never modifies it.
                mapped = np.memmap(self.path, dtype="<f4", mode="r", offset=offset, shape=tuple(template.shape))
                state[key] = torch.from_numpy(mapped)
                continue
            data = torch.empty(template.shape, dtype=torch.float32)
            with self.path.open("rb", buffering=0) as f:
                f.seek(offset)
                if f.readinto(memoryview(data.numpy()).cast("B")) != size:
                    raise EOFError(key)
            state[key] = data.to(device)
        module.load_state_dict(state, assign=True)


class IndexedRunner(StreamingModel):
    """Map packed block fields directly to byte ranges in the original safetensors file."""
    def _file_chunks(self, group):
        width = self.host.shape[1]
        for i in range(*group):
            fields, size = self.layouts[i]
            used = 0
            for name, tensor, local in fields:
                offset, count = self.weights.bounds(self.prefixes[i]+"."+name.removeprefix("block."), tensor)
                if local != used:
                    raise ValueError("Unexpected padding in SDXL layer")
                for j in range(0, count, width):
                    yield self.weights.path, offset+j, min(width, count-j)
                used += count
            if used != size:
                raise ValueError("Unexpected trailing padding")


def relay(unet, weights, pool):
    parts = [(f"down_blocks.{i}", b, "down") for i,b in enumerate(unet.down_blocks)]
    parts += [("mid_block", unet.mid_block, "mid")]
    parts += [(f"up_blocks.{i}", b, "up") for i,b in enumerate(unet.up_blocks)]
    for name in ("conv_in","conv_norm_out","conv_out","time_embedding","add_embedding"):
        weights.materialize(getattr(unet,name),name,"cuda")
    runner = IndexedRunner(Stem(unet.conv_in), FinalImage(unet.conv_norm_out,unet.conv_act,unet.conv_out),
                           [ConditionalStage(b,role) for _,b,role in parts], [weights.path]*len(parts),
                           pool*MIB, host_budget="128MiB")
    runner.prefixes = [name for name,_,_ in parts]
    runner.weights = weights
    if not runner.chunked:
        raise ValueError("Indexed SDXL reader requires chunked host staging")
    def predict(x,t,context,added):
        emb = unet.time_embedding(unet.time_proj(t.expand(x.shape[0])))
        aug = unet.get_aug_embed(emb=emb, encoder_hidden_states=context, added_cond_kwargs=added)
        return runner(x,temb=emb+aug,context=context)
    return predict, dict(pool_mib=runner.pool.numel()/MIB,slots=runner.plan.slots)


def external(unet, weights, method, budget, scratch):
    leaves = {m:n for n,m in unet.named_modules() if list(m.parameters(recurse=False))}
    order = {}
    def record(m, inputs):
        order.setdefault(m, len(order))
    hooks = [m.register_forward_pre_hook(record) for m in leaves]
    try:
        with torch.device("meta"):
            unet(torch.empty(1,4,8,8),torch.empty(1),torch.empty(1,77,2048),
                 added_cond_kwargs=dict(text_embeds=torch.empty(1,1280),time_ids=torch.empty(1,6)))
    finally:
        for hook in hooks:
            hook.remove()
    if set(order) != set(leaves):
        raise ValueError("Untraced U-Net parameters")
    from accelerate import disk_offload
    remaining = budget*MIB
    streamed = []
    for module in order:
        name = leaves[module]
        size = sum(p.numel()*4 for p in module.parameters())
        if list(module.children()):
            raise ValueError(name)
        keep = size <= remaining
        source = "mapped" if method == "mmgp-mapped" else "cpu"
        weights.materialize(module,name,"cuda" if keep else source)
        if keep:
            remaining -= size
        elif method == "accelerate":
            disk_offload(module,str(scratch / name),execution_device=torch.device("cuda:0"))
        else:
            streamed.append((module,size))
    def predict(x,t,context,added):
        return unet(x,t,context,added_cond_kwargs=added).sample
    if method.startswith("mmgp"):
        from mmgp import offload
        class OrderedTower(nn.Module):
            def __init__(self):
                super().__init__()
                self.groups = nn.ModuleList()
                used = 0
                for module,size in streamed:
                    if not self.groups or used + size > 64*MIB:
                        self.groups.append(nn.ModuleList())
                        used = 0
                    self.groups[-1].append(module)
                    used += size
            def forward(self,x,t,context,added):
                return unet(x,t,context,added_cond_kwargs=added).sample
        predict = OrderedTower()
        offload.all({"transformer":predict},budgets={"transformer":64},pinnedMemory=method=="mmgp",
                    quantizeTransformer=False,convertWeightsFloatTo=None,asyncTransfers=True)
        torch.set_default_device("cpu")
    return predict, dict(resident_mib=budget-remaining/MIB)


def encode(folder):
    from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextModelWithProjection
    hidden = []
    for suffix, cls in (("",CLIPTextModel),("_2",CLIPTextModelWithProjection)):
        tok = CLIPTokenizer.from_pretrained(folder/("tokenizer"+suffix),local_files_only=True)
        model = cls.from_pretrained(folder/("text_encoder"+suffix),local_files_only=True,dtype=torch.float32).eval()
        ids = tok(PROMPT,padding="max_length",max_length=77,truncation=True,return_tensors="pt").input_ids
        result = model(ids,output_hidden_states=True)
        hidden.append(result.hidden_states[-2].clone())
        if suffix:
            pooled = result.text_embeds.clone()
        del model, result
        gc.collect()
    return torch.cat(hidden,dim=-1).cuda(), pooled.cuda()


@torch.inference_mode()
def generate(a):
    from diffusers import AutoencoderKL, UNet2DConditionModel, EulerAncestralDiscreteScheduler
    torch.set_num_threads(4)
    if (a.checkpoint/"revision.txt").read_text().strip()!=REVISION:
        raise ValueError("Unexpected checkpoint revision")
    torch.cuda.set_per_process_memory_fraction(a.gpu_mib*MIB / torch.cuda.get_device_properties(0).total_memory)
    start = time.perf_counter()
    print("STAGE text encoding",flush=True)
    context, pooled = encode(a.checkpoint)
    vae = AutoencoderKL.from_pretrained(a.checkpoint/"vae",local_files_only=True).eval().cuda()
    scheduler = EulerAncestralDiscreteScheduler.from_pretrained(a.checkpoint/"scheduler",local_files_only=True)
    with torch.device("meta"):
        unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(a.checkpoint/"unet")).eval()
    weights = Weights(a.checkpoint/"unet/diffusion_pytorch_model.safetensors")
    print("STAGE weight placement",flush=True)
    if a.method=="relay":
        predict, settings = relay(unet,weights,a.pool_mib)
    else:
        predict, settings = external(unet,weights,a.method,a.resident_mib,a.scratch)
    torch.cuda.synchronize()
    setup = time.perf_counter()-start
    print("STAGE denoising",flush=True)
    gen = torch.Generator(device="cuda").manual_seed(42)
    scheduler.set_timesteps(4,device="cuda")
    x = torch.randn((1,4,64,64),device="cuda",generator=gen)*scheduler.init_noise_sigma
    added = dict(text_embeds=pooled,time_ids=torch.tensor([[512,512,0,0,512,512]],device="cuda",dtype=torch.float32))
    latent_hashes = []
    for t in scheduler.timesteps:
        eps = predict(scheduler.scale_model_input(x,t),t,context,added)
        x = scheduler.step(eps,t,x,generator=gen).prev_sample
        latent_hashes.append(hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest())
    print("STAGE decode",flush=True)
    if a.method.startswith("mmgp"):
        from mmgp import offload
        offload.last_offload_obj.release()
        torch.set_default_device("cpu")
    del predict, unet
    gc.collect()
    torch.cuda.empty_cache()
    pixels = decode(vae,x)
    seconds = time.perf_counter()-start
    mem = psutil.Process().memory_info()
    info = dict(status="ok", method=a.method, ram_gib=a.ram_gib, gpu_limit_mib=a.gpu_mib,
                peak_gpu_mib=torch.cuda.max_memory_allocated()/MIB, reserved_gpu_mib=torch.cuda.max_memory_reserved()/MIB,
                peak_private_mib=mem.peak_pagefile/MIB,peak_working_set_mib=mem.peak_wset/MIB,
                seconds=seconds, setup_seconds=setup, rgb_sha256=hashlib.sha256(pixels.numpy().tobytes()).hexdigest(),
                latent_sha256=latent_hashes,settings=settings)
    Image.fromarray(pixels.numpy()).save(a.output.with_suffix(".png"))
    a.output.write_text(json.dumps(info,indent=2))
    print(json.dumps(info),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method",choices=("relay","mmgp","mmgp-mapped","accelerate"),required=True)
    p.add_argument("--checkpoint",type=Path,default=Path("models/sdxl-turbo"))
    p.add_argument("--ram-gib",type=int,required=True)
    p.add_argument("--gpu-mib",type=int,default=5632)
    p.add_argument("--pool-mib",type=int,default=4608)
    p.add_argument("--resident-mib",type=int,default=3600)
    p.add_argument("--scratch",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    limit_current_process(a.ram_gib*2**30)
    with torch.cuda.stream(torch.cuda.Stream()):
        generate(a)


if __name__=="__main__":
    main()
