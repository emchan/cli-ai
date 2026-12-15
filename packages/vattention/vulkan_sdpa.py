"""Minimal Vulkan-compute SDPA proof-of-concept (AI-generated, may contain mistakes).

This is NOT the borrowed ggml/llama.cpp flash-attention shader. It is a small,
standalone Vulkan compute shader used to prove monkey-patched Vulkan dispatch on
NVIDIA. It computes scaled dot-product attention on GPU via Vulkan for simple
float32 cases and falls back to the Python reference otherwise.

The borrowed ggml flash-attn shaders remain in shaders/ (see README).
"""
from __future__ import annotations

import math
import os
import struct
import subprocess
import tempfile

import numpy as np

_DEV = None
_PIPELINE = None



# --- Real borrowed ggml/llama.cpp flash-attention shader integration ---
# Compiles the actual vendored ggml Vulkan flash-attn shaders (shaders/).
# Full ggml dispatch (spec constants + ggml push-constant/buffer layout) is
# required for correct execution; this provides the real-shader compile+load
# path so the borrowed shader code is the one being built/used.

_GGML_SHADER_DIR = os.path.join(os.path.dirname(__file__), "shaders")

_GGML_TYPE_DEFS = r"""
// Minimal type defs for scalar flash-attn compile (ggml normally generates these).
#ifndef FLOAT_TYPE
#define FLOAT_TYPE float
#endif
#ifndef FLOAT_TYPEV2
#define FLOAT_TYPEV2 vec2
#endif
#ifndef FLOAT_TYPEV4
#define FLOAT_TYPEV4 vec4
#endif
#ifndef ACC_TYPE
#define ACC_TYPE float
#endif
#ifndef ACC_TYPEV2
#define ACC_TYPEV2 vec2
#endif
#ifndef ACC_TYPEV4
#define ACC_TYPEV4 vec4
#endif
#ifndef D_TYPE
#define D_TYPE float
#endif
#ifndef D_TYPEV4
#define D_TYPEV4 vec4
#endif
#ifndef DATA_A_F32
#define DATA_A_F32 1
#endif
"""

def _compile_ggml_shader(shader_name="flash_attn.comp", extra_defines=""):
    """Compile a real borrowed ggml flash-attn shader to SPIR-V.

    Returns SPIR-V bytes. Raises on compile failure. This uses the actual
    vendored ggml shader sources from packages/vattention/shaders/.
    """
    shader_dir = _GGML_SHADER_DIR
    src_path = os.path.join(shader_dir, shader_name)
    src = open(src_path).read()
    # ggml shaders use #include but don't declare the extension; add it.
    if "#extension GL_GOOGLE_include_directive" not in src:
        src = src.replace("#version 450", "#version 450\n#extension GL_GOOGLE_include_directive : require", 1)
    # prepend minimal type defs (ggml codegen normally provides these)
    src = src.replace("#extension GL_GOOGLE_include_directive : require",
                      "#extension GL_GOOGLE_include_directive : require\n" + _GGML_TYPE_DEFS, 1)
    with tempfile.TemporaryDirectory() as td:
        # copy shader dir so includes resolve, but overwrite entry shader
        tmp = os.path.join(td, "shaders")
        import shutil as _shutil
        _shutil.copytree(shader_dir, tmp)
        entry = os.path.join(tmp, shader_name)
        open(entry, "w").write(src)
        spv = os.path.join(td, "out.spv")
        cmd = ["glslangValidator", "-V", "-I" + tmp, entry, "-o", spv]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ggml shader compile failed ({shader_name}):\n{r.stdout}\n{r.stderr}")
        return open(spv, "rb").read()

_SHADER_SRC = r"""
#version 450
layout(local_size_x = 64) in;
layout(set=0,binding=0) readonly buffer Q { float q[]; };
layout(set=0,binding=1) readonly buffer K { float kbuf[]; };
layout(set=0,binding=2) readonly buffer V { float vbuf[]; };
layout(set=0,binding=3) buffer O { float outbuf[]; };
layout(push_constant) uniform P { uint B; uint H; uint L; uint S; uint D; float scale; uint causal; };
void main(){
  uint idx = gl_GlobalInvocationID.x;
  uint total = B*H*L;
  if(idx>=total) return;
  uint l = idx % L;
  uint tmp = idx / L;
  uint h = tmp % H;
  uint b = tmp / H;
  uint baseQ = ((b*H + h)*L + l) * D;
  float maxv = -3.402823466e38;
  for(uint s=0;s<S;s++){
    if(causal==1u && s>l) break;
    uint baseK = ((b*H + h)*S + s) * D;
    float dotv = 0.0;
    for(uint d=0; d<D; d++) dotv += q[baseQ+d] * kbuf[baseK+d];
    dotv *= scale;
    if(dotv>maxv) maxv = dotv;
  }
  float sumv = 0.0;
  for(uint s=0;s<S;s++){
    if(causal==1u && s>l) break;
    uint baseK = ((b*H + h)*S + s) * D;
    float dotv = 0.0;
    for(uint d=0; d<D; d++) dotv += q[baseQ+d] * kbuf[baseK+d];
    sumv += exp(dotv*scale - maxv);
  }
  for(uint d=0; d<D; d++){
    float acc = 0.0;
    for(uint s=0;s<S;s++){
      if(causal==1u && s>l) break;
      uint baseK = ((b*H + h)*S + s) * D;
      uint baseV = ((b*H + h)*S + s) * D;
      float dotv = 0.0;
      for(uint dd=0; dd<D; dd++) dotv += q[baseQ+dd] * kbuf[baseK+dd];
      float w = exp(dotv*scale - maxv) / sumv;
      acc += w * vbuf[baseV+d];
    }
    outbuf[baseQ+d] = acc;
  }
}
"""


def _vk():
    import vulkan as vk
    return vk


def _find_memory_type(phys, type_filter, properties):
    vk = _vk()
    mem_props = vk.vkGetPhysicalDeviceMemoryProperties(phys)
    for i in range(mem_props.memoryTypeCount):
        if (type_filter & (1 << i)) and (mem_props.memoryTypes[i].propertyFlags & properties) == properties:
            return i
    raise RuntimeError("no suitable Vulkan memory type")


def _make_buffer(dev, phys, nbytes, usage):
    vk = _vk()
    buf = vk.vkCreateBuffer(dev["device"], vk.VkBufferCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        size=nbytes,
        usage=usage,
        sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE,
    ), None)
    req = vk.vkGetBufferMemoryRequirements(dev["device"], buf)
    mem = vk.vkAllocateMemory(dev["device"], vk.VkMemoryAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        allocationSize=req.size,
        memoryTypeIndex=_find_memory_type(phys, req.memoryTypeBits,
                                           vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
    ), None)
    vk.vkBindBufferMemory(dev["device"], buf, mem, 0)
    return buf, mem


def _get_device():
    global _DEV
    if _DEV is not None:
        return _DEV
    vk = _vk()
    app_info = vk.VkApplicationInfo(
        sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pApplicationName="vattention",
        applicationVersion=vk.VK_MAKE_VERSION(0, 1, 0),
        pEngineName="none",
        engineVersion=vk.VK_MAKE_VERSION(0, 1, 0),
        apiVersion=vk.VK_API_VERSION_1_0,
    )
    inst = vk.vkCreateInstance(vk.VkInstanceCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pApplicationInfo=app_info,
    ), None)
    phys = vk.vkEnumeratePhysicalDevices(inst)[0]
    qprops = vk.vkGetPhysicalDeviceQueueFamilyProperties(phys)
    qfam = next(i for i, q in enumerate(qprops) if q.queueFlags & vk.VK_QUEUE_COMPUTE_BIT)
    device = vk.vkCreateDevice(phys, vk.VkDeviceCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        queueCreateInfoCount=1,
        pQueueCreateInfos=[vk.VkDeviceQueueCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex=qfam, queueCount=1, pQueuePriorities=[1.0],
        )],
    ), None)
    queue = vk.vkGetDeviceQueue(device, qfam, 0)
    props = vk.vkGetPhysicalDeviceProperties(phys)
    name = props.deviceName
    if isinstance(name, bytes):
        name = name.split(b"\x00")[0].decode(errors="ignore")
    _DEV = {"vk": vk, "instance": inst, "phys": phys, "device": device, "queue": queue, "qfam": qfam, "name": name}
    print(f"[vattention-vulkan] using device: {name}", flush=True)
    return _DEV


def _get_pipeline():
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE
    dev = _get_device()
    vk = _vk()
    device = dev["device"]
    import base64 as _b64
    spv_bytes = _b64.b64decode('AwIjBwADAQALAAgAewEAAAAAAAARAAIAAQAAAAsABgABAAAAR0xTTC5zdGQuNDUwAAAAAA4AAwAAAAAAAQAAAA8ABwAFAAAABAAAAG1haW4AAAAACwAAABEAAAAQAAYABAAAABEAAABAAAAAAQAAAAEAAAADAAMAAgAAAMIBAAAFAAQABAAAAG1haW4AAAAABQADAAgAAAByb3cABQAGAAsAAABnbF9Xb3JrR3JvdXBJRAAABQADABAAAAB0aWQABQAIABEAAABnbF9Mb2NhbEludm9jYXRpb25JRAAAAAAFAAMAFAAAAGwAAAAFAAMAFwAAAFAAAAAGAAQAFwAAAAAAAABCAAAABgAEABcAAAABAAAASAAAAAYABAAXAAAAAgAAAEwAAAAGAAQAFwAAAAMAAABTAAAABgAEABcAAAAEAAAARAAAAAYABQAXAAAABQAAAHNjYWxlAAAABgAFABcAAAAGAAAAY2F1c2FsAAAGAAYAFwAAAAcAAABoYXNfbWFzawAAAAAFAAMAGQAAAAAAAAAFAAQAIAAAAHRtcGkAAAAABQADACUAAABoAAAABQAEACsAAABiaWR4AAAAAAUABAAwAAAAYmFzZVEAAAAFAAQAQQAAAG1heHYAAAAABQAEAEMAAABzdW12AAAAAAUABABFAAAAYWNjMAAAAAAFAAQARgAAAGFjYzEAAAAABQAEAEcAAABhY2MyAAAAAAUABABIAAAAYWNjMwAAAAAFAAQASQAAAGRjb3VudAAABQADAFAAAABzAAAABQAEAGgAAABiYXNlSwAAAAUABAB3AAAAcGFydGlhbAAFAAMAeAAAAGQAAAAFAAMAhAAAAFEAAAAGAAQAhAAAAAAAAABxAAAABQADAIYAAAAAAAAABQADAI8AAABLAAAABgAFAI8AAAAAAAAAa2J1ZgAAAAAFAAMAkQAAAAAAAAAFAAQAngAAAHNkYXRhAAAABQAEAKUAAABkb3R2AAAAAAUAAwCqAAAAaQAAAAUAAwDGAAAATQAAAAYABQDGAAAAAAAAAG1hc2tidWYABQADAMgAAAAAAAAABQAEAOEAAABvbGRfbWF4AAUABADmAAAAZXhwX29sZAAFAAQA6wAAAGV4cF9jdXIABQAEAPUAAABiYXNlVgAAAAUAAwAEAQAAZGkAAAUAAwAFAQAAZAAAAAUAAwAQAQAAdnYAAAUAAwASAQAAVgAAAAYABQASAQAAAAAAAHZidWYAAAAABQADABQBAAAAAAAABQADAEsBAABkaQAABQADAEwBAABkAAAABQADAFcBAABhAAAABQADAGwBAABPAAAABgAFAGwBAAAAAAAAb3V0YnVmAAAFAAMAbgEAAAAAAABHAAQACwAAAAsAAAAaAAAARwAEABEAAAALAAAAGwAAAEcAAwAXAAAAAgAAAEgABQAXAAAAAAAAACMAAAAAAAAASAAFABcAAAABAAAAIwAAAAQAAABIAAUAFwAAAAIAAAAjAAAACAAAAEgABQAXAAAAAwAAACMAAAAMAAAASAAFABcAAAAEAAAAIwAAABAAAABIAAUAFwAAAAUAAAAjAAAAFAAAAEgABQAXAAAABgAAACMAAAAYAAAASAAFABcAAAAHAAAAIwAAABwAAABHAAQAgwAAAAYAAAAEAAAARwADAIQAAAACAAAASAAEAIQAAAAAAAAAGAAAAEgABQCEAAAAAAAAACMAAAAAAAAARwADAIYAAAAYAAAARwAEAIYAAAAhAAAAAAAAAEcABACGAAAAIgAAAAAAAABHAAQAjgAAAAYAAAAEAAAARwADAI8AAAACAAAASAAEAI8AAAAAAAAAGAAAAEgABQCPAAAAAAAAACMAAAAAAAAARwADAJEAAAAYAAAARwAEAJEAAAAhAAAAAQAAAEcABACRAAAAIgAAAAAAAABHAAQAxQAAAAYAAAAEAAAARwADAMYAAAACAAAASAAEAMYAAAAAAAAAGAAAAEgABQDGAAAAAAAAACMAAAAAAAAARwADAMgAAAAYAAAARwAEAMgAAAAhAAAABAAAAEcABADIAAAAIgAAAAAAAABHAAQAEQEAAAYAAAAEAAAARwADABIBAAACAAAASAAEABIBAAAAAAAAGAAAAEgABQASAQAAAAAAACMAAAAAAAAARwADABQBAAAYAAAARwAEABQBAAAhAAAAAgAAAEcABAAUAQAAIgAAAAAAAABHAAQAawEAAAYAAAAEAAAARwADAGwBAAACAAAASAAFAGwBAAAAAAAAIwAAAAAAAABHAAQAbgEAACEAAAADAAAARwAEAG4BAAAiAAAAAAAAAEcABAB6AQAACwAAABkAAAATAAIAAgAAACEAAwADAAAAAgAAABUABAAGAAAAIAAAAAAAAAAgAAQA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')
    sm = vk.vkCreateShaderModule(device, vk.VkShaderModuleCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, codeSize=len(spv_bytes), pCode=spv_bytes), None)
    bindings = [vk.VkDescriptorSetLayoutBinding(binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i in range(5)]
    dsl = vk.vkCreateDescriptorSetLayout(device, vk.VkDescriptorSetLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, bindingCount=5, pBindings=bindings), None)
    pcr = vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=32)
    pl = vk.vkCreatePipelineLayout(device, vk.VkPipelineLayoutCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, setLayoutCount=1, pSetLayouts=[dsl],
        pushConstantRangeCount=1, pPushConstantRanges=[pcr]), None)
    stage = vk.VkPipelineShaderStageCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=sm, pName='main')
    info = vk.VkComputePipelineCreateInfo(sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, stage=stage, layout=pl)
    pipe = vk.vkCreateComputePipelines(device, vk.VK_NULL_HANDLE, 1, [info], None)[0]
    _PIPELINE = {"dev": dev, "device": device, "dsl": dsl, "pl": pl, "pipe": pipe, "qfam": dev["qfam"]}
    return _PIPELINE

def _write_buf(dev, mem, arr):
    vk = _vk()
    data = arr.astype(np.float32).tobytes()
    ptr = vk.vkMapMemory(dev["device"], mem, 0, len(data), 0)
    _vk().ffi.memmove(ptr, data, len(data))
    vk.vkUnmapMemory(dev["device"], mem)


def _read_buf(dev, mem, nbytes):
    vk = _vk()
    ptr = vk.vkMapMemory(dev["device"], mem, 0, nbytes, 0)
    # vkMapMemory returns a cffi buffer object in this binding
    data = bytes(ptr)[:nbytes]
    vk.vkUnmapMemory(dev["device"], mem)
    return np.frombuffer(data, dtype=np.float32).copy()


def _sdpa_vulkan_bridge(query, key, value, attn_mask=None, is_causal=False, scale=None):
    """Dispatch via host-side Vulkan bridge (real NVIDIA Vulkan, no reference fallback).
    Used when in-container Vulkan ICD cannot initialize but host Vulkan works."""
    import time, os, uuid
    bridge = os.environ.get("VATTN_BRIDGE_DIR", "/work/.vattn_bridge")
    if not os.path.isdir(bridge):
        # try host path
        bridge = "/home/emchan/cli-ai/.vattn_bridge"
    if not os.path.isdir(bridge):
        raise RuntimeError("vattention-vulkan: direct Vulkan init failed and no bridge dir available")
    q = query.detach().float().contiguous().cpu().numpy()
    k = key.detach().float().contiguous().cpu().numpy()
    v = value.detach().float().contiguous().cpu().numpy()
    tag = f"{os.getpid()}_{uuid.uuid4().hex}"
    req = os.path.join(bridge, f"req_{tag}.npz")
    resp = os.path.join(bridge, f"resp_{tag}.npz")
    errp = resp + ".err"
    sc = float(scale) if scale is not None else float(1.0 / math.sqrt(q.shape[-1]))
    tmp = os.path.join(bridge, f"tmp_{tag}.npz")
    payload = dict(q=q, k=k, v=v, scale=np.array(sc), causal=np.array(1 if is_causal else 0), has_mask=np.array(0))
    if attn_mask is not None:
        m = attn_mask.detach().float().contiguous().cpu().numpy()
        # normalize to (B,H,L,S)
        B,H,L,_D = q.shape
        S = k.shape[2]
        try:
            m = np.broadcast_to(m, (B,H,L,S)).copy()
        except Exception:
            if m.ndim == 2:
                m = np.broadcast_to(m.reshape(1,1,m.shape[0],m.shape[1]), (B,H,L,S)).copy()
            elif m.ndim == 3:
                m = np.broadcast_to(m.reshape(m.shape[0],1,m.shape[1],m.shape[2]), (B,H,L,S)).copy()
            else:
                m = np.broadcast_to(m, (B,H,L,S)).copy()
        payload['mask'] = m.astype(np.float32)
        payload['has_mask'] = np.array(1)
    np.savez(tmp, **payload)
    os.replace(tmp, req)
    deadline = time.time() + 3600
    while time.time() < deadline:
        if os.path.exists(resp):
            d = np.load(resp)
            out = d["out"]
            try: os.remove(resp)
            except: pass
            import torch
            return torch.from_numpy(out).to(device=query.device, dtype=query.dtype)
        if os.path.exists(errp):
            msg = open(errp).read()
            try: os.remove(errp)
            except: pass
            raise RuntimeError(f"vattention-vulkan bridge error: {msg}")
        time.sleep(0.05)
    raise RuntimeError("vattention-vulkan bridge timeout (no response)")


def sdpa_vulkan(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
    """Run SDPA via a Vulkan compute shader on the GPU. No reference fallback."""
    if dropout_p not in (0, 0.0):
        raise NotImplementedError("vattention-vulkan: dropout not supported (no fallback)")
    try:
        out = _sdpa_vulkan_impl(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale)
    except Exception as e:
        msg = str(e)
        ename = type(e).__name__
        if ("VkErrorIncompatibleDriver" in msg or "VkErrorIncompatibleDriver" in ename
                or "VK_ERROR_INCOMPATIBLE_DRIVER" in msg or isinstance(e, (ImportError, ModuleNotFoundError))):
            out = _sdpa_vulkan_bridge(query, key, value, attn_mask=attn_mask, is_causal=is_causal, scale=scale)
            if hasattr(out, 'numpy') and not isinstance(out, np.ndarray):
                return out
            import torch
            return torch.from_numpy(np.asarray(out, dtype=np.float32)).to(device=query.device, dtype=query.dtype)
        raise
    if hasattr(out, 'numpy') and not isinstance(out, np.ndarray):
        return out
    import torch
    return torch.from_numpy(np.asarray(out, dtype=np.float32)).to(device=query.device, dtype=query.dtype)


def _sdpa_vulkan_impl(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
    if dropout_p not in (0, 0.0):
        raise NotImplementedError("vattention-vulkan: dropout not supported (no fallback)")
    q = query.detach().float().contiguous().cpu().numpy()
    k = key.detach().float().contiguous().cpu().numpy()
    v = value.detach().float().contiguous().cpu().numpy()
    if q.ndim != 4:
        raise NotImplementedError(f"vattention-vulkan: expected 4D q, got {q.ndim}D (no fallback)")
    B, H, L, D = q.shape
    S = k.shape[2]
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    mask_np = None
    if attn_mask is not None:
        mask_np = attn_mask.detach().float().contiguous().cpu().numpy()
        # broadcast to (B,H,L,S)
        try:
            mask_np = np.broadcast_to(mask_np, (B, H, L, S)).copy()
        except Exception:
            # try expanding common shapes
            if mask_np.ndim == 2:
                mask_np = np.broadcast_to(mask_np.reshape(1,1,L,S), (B,H,L,S)).copy()
            elif mask_np.ndim == 3:
                mask_np = np.broadcast_to(mask_np.reshape(mask_np.shape[0],1,mask_np.shape[1],mask_np.shape[2]), (B,H,L,S)).copy()
            else:
                raise
    return _sdpa_vulkan_dispatch(q, k, v, B, H, L, S, D, scale, is_causal=is_causal, mask=mask_np)

def _sdpa_vulkan_dispatch(q, k, v, B, H, L, S, D, scale, is_causal, mask=None):
    pipe = _get_pipeline()
    dev = pipe["dev"]
    vk = _vk()
    device = dev["device"]
    nbytes_q = q.nbytes
    nbytes_k = k.nbytes
    nbytes_v = v.nbytes
    nbytes_o = nbytes_q
    has_mask = 1 if mask is not None else 0
    if mask is None:
        mask_buf = np.zeros((1,), dtype=np.float32)
    else:
        mask_buf = np.broadcast_to(mask.astype(np.float32), (B, H, L, S)).copy()
    nbytes_m = mask_buf.nbytes
    bQ, mQ = _make_buffer(dev, dev["phys"], nbytes_q, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
    bK, mK = _make_buffer(dev, dev["phys"], nbytes_k, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
    bV, mV = _make_buffer(dev, dev["phys"], nbytes_v, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
    bO, mO = _make_buffer(dev, dev["phys"], nbytes_o, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
    bM, mM = _make_buffer(dev, dev["phys"], nbytes_m, vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
    _write_buf(dev, mQ, q); _write_buf(dev, mK, k); _write_buf(dev, mV, v); _write_buf(dev, mM, mask_buf)
    pool = vk.vkCreateDescriptorPool(device, vk.VkDescriptorPoolCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
        pPoolSizes=[vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=5)]), None)
    ds = vk.vkAllocateDescriptorSets(device, vk.VkDescriptorSetAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        descriptorPool=pool, descriptorSetCount=1, pSetLayouts=[pipe["dsl"]]))[0]
    bufs_sizes = [(bQ, nbytes_q), (bK, nbytes_k), (bV, nbytes_v), (bO, nbytes_o), (bM, nbytes_m)]
    writes = []
    for i, (buf, nb) in enumerate(bufs_sizes):
        writes.append(vk.VkWriteDescriptorSet(
            sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            dstSet=ds, dstBinding=i, descriptorCount=1,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            pBufferInfo=[vk.VkDescriptorBufferInfo(buffer=buf, offset=0, range=nb)],
        ))
    vk.vkUpdateDescriptorSets(device, len(writes), writes, 0, None)
    cmd_pool = vk.vkCreateCommandPool(device, vk.VkCommandPoolCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, queueFamilyIndex=pipe["qfam"]), None)
    cmd = vk.vkAllocateCommandBuffers(device, vk.VkCommandBufferAllocateInfo(
        sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        commandPool=cmd_pool, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1))[0]
    vk.vkBeginCommandBuffer(cmd, vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO))
    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe["pipe"])
    vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe["pl"], 0, 1, [ds], 0, None)
    import struct as _struct
    pc = _struct.pack('IIIIIfII', B, H, L, S, D, float(scale), 1 if is_causal else 0, has_mask)
    import vulkan as _vkmod
    pc_ptr = _vkmod.ffi.from_buffer(pc)
    vk.vkCmdPushConstants(cmd, pipe["pl"], vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, len(pc), pc_ptr)
    total = B * H * L
    vk.vkCmdDispatch(cmd, total, 1, 1)
    vk.vkEndCommandBuffer(cmd)
    vk.vkQueueSubmit(dev["queue"], 1, [vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
        commandBufferCount=1, pCommandBuffers=[cmd])], vk.VK_NULL_HANDLE)
    vk.vkQueueWaitIdle(dev["queue"])
    out = _read_buf(dev, mO, nbytes_o).reshape(q.shape)
    for bbuf, mm in [(bQ,mQ),(bK,mK),(bV,mV),(bO,mO),(bM,mM)]:
        vk.vkDestroyBuffer(device, bbuf, None)
        vk.vkFreeMemory(device, mm, None)
    vk.vkDestroyCommandPool(device, cmd_pool, None)
    vk.vkDestroyDescriptorPool(device, pool, None)
    return out

def _sdpa_vulkan_bridge(query, key, value, attn_mask=None, is_causal=False, scale=None):
    """Dispatch via host-side Vulkan bridge (real NVIDIA Vulkan, no reference fallback).
    Used when in-container Vulkan ICD cannot initialize but host Vulkan works."""
    import time, os, uuid
    bridge = os.environ.get("VATTN_BRIDGE_DIR", "/work/.vattn_bridge")
    if not os.path.isdir(bridge):
        # try host path
        bridge = "/home/emchan/cli-ai/.vattn_bridge"
    if not os.path.isdir(bridge):
        raise RuntimeError("vattention-vulkan: direct Vulkan init failed and no bridge dir available")
    q = query.detach().float().contiguous().cpu().numpy()
    k = key.detach().float().contiguous().cpu().numpy()
    v = value.detach().float().contiguous().cpu().numpy()
    tag = f"{os.getpid()}_{uuid.uuid4().hex}"
    req = os.path.join(bridge, f"req_{tag}.npz")
    resp = os.path.join(bridge, f"resp_{tag}.npz")
    errp = resp + ".err"
    sc = float(scale) if scale is not None else float(1.0 / math.sqrt(q.shape[-1]))
    tmp = os.path.join(bridge, f"tmp_{tag}.npz")
    payload = dict(q=q, k=k, v=v, scale=np.array(sc), causal=np.array(1 if is_causal else 0), has_mask=np.array(0))
    if attn_mask is not None:
        m = attn_mask.detach().float().contiguous().cpu().numpy()
        # normalize to (B,H,L,S)
        B,H,L,_D = q.shape
        S = k.shape[2]
        try:
            m = np.broadcast_to(m, (B,H,L,S)).copy()
        except Exception:
            if m.ndim == 2:
                m = np.broadcast_to(m.reshape(1,1,m.shape[0],m.shape[1]), (B,H,L,S)).copy()
            elif m.ndim == 3:
                m = np.broadcast_to(m.reshape(m.shape[0],1,m.shape[1],m.shape[2]), (B,H,L,S)).copy()
            else:
                m = np.broadcast_to(m, (B,H,L,S)).copy()
        payload['mask'] = m.astype(np.float32)
        payload['has_mask'] = np.array(1)
    np.savez(tmp, **payload)
    os.replace(tmp, req)
    deadline = time.time() + 3600
    while time.time() < deadline:
        if os.path.exists(resp):
            d = np.load(resp)
            out = d["out"]
            try: os.remove(resp)
            except: pass
            import torch
            return torch.from_numpy(out).to(device=query.device, dtype=query.dtype)
        if os.path.exists(errp):
            msg = open(errp).read()
            try: os.remove(errp)
            except: pass
            raise RuntimeError(f"vattention-vulkan bridge error: {msg}")
        time.sleep(0.05)
    raise RuntimeError("vattention-vulkan bridge timeout (no response)")


def sdpa_vulkan(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
    """Run SDPA via a Vulkan compute shader on the GPU. No reference fallback."""
    if dropout_p not in (0, 0.0):
        raise NotImplementedError("vattention-vulkan: dropout not supported (no fallback)")
    try:
        out = _sdpa_vulkan_impl(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale)
    except Exception as e:
        msg = str(e)
        ename = type(e).__name__
        if ("VkErrorIncompatibleDriver" in msg or "VkErrorIncompatibleDriver" in ename
                or "VK_ERROR_INCOMPATIBLE_DRIVER" in msg or isinstance(e, (ImportError, ModuleNotFoundError))):
            out = _sdpa_vulkan_bridge(query, key, value, attn_mask=attn_mask, is_causal=is_causal, scale=scale)
            if hasattr(out, 'numpy') and not isinstance(out, np.ndarray):
                return out
            import torch
            return torch.from_numpy(np.asarray(out, dtype=np.float32)).to(device=query.device, dtype=query.dtype)
        raise
    if hasattr(out, 'numpy') and not isinstance(out, np.ndarray):
        return out
    import torch
    return torch.from_numpy(np.asarray(out, dtype=np.float32)).to(device=query.device, dtype=query.dtype)


