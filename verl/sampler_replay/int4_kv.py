"""Packed INT4 KV cache for vLLM 0.29's Triton backend; kernels live in int4_kv.cu.
Selected by kv_cache_dtype: int4_per_token_head. See docs/quantization.md.

Q/K use a normalized Hadamard transform after RoPE, without random signs, following QuaRot
(Ashkboos et al., NeurIPS 2024, arXiv:2404.00456; github.com/spcl/QuaRot). No QuaRot code is used.
V stays unrotated. Each 128-element K/V vector has 64 code bytes plus FP16 scale/offset: 136 bytes per slot.
Scale s=max((max-min)/15, 2^-24) and offset m=min round to FP16 first; c=clamp(floor((x-m)/s+0.5),0,15).
Decode uses bf16 operands, fp32 accumulation/online softmax, and one bf16 rounding of P * V scale.
Prefill uses BF16 attention over the full new context; prefix caching and chunked prefill must be off (asserted).
All-one-token steps, including one-token prompts, use INT4 decode. Compilation flushes fp32 subnormals to zero.
"""

import functools
import math
from pathlib import Path

import numpy as np
import torch
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl, TritonAttentionMetadataBuilder
from vllm.v1.attention.ops import int4_per_token_head as ops
from vllm.v1.kv_cache_interface import KVQuantMode

_VLLM_FORWARD = TritonAttentionImpl.forward


@functools.cache
def _cuda(name, qpk, hkv, slot, v_off, align, hopper):
    """Compile/cache a kernel specialized to head counts, byte layout, slot alignment and GPU generation."""
    import cupy

    assert align % 8 == 0 and v_off % 4 == 0, (align, v_off)
    options = (
        f"-DQPK={qpk}",
        f"-DHKV={hkv}",
        f"-DSLOT={slot}",
        f"-DV_OFF={v_off}",
        f"-DK_ALIGN={16 if align % 16 == 0 else 8}",
    )
    if hopper:  # 4 programs per SM (int4_kv.cu)
        options += ("-DV_LATE",)
    return cupy.RawKernel(Path(__file__).with_name("int4_kv.cu").read_text(), name, options=options)


def _layout(key_cache, value_cache):
    """Return (slot byte stride, V byte offset, slot alignment, Hopper-or-later flag) for kernel specialization."""
    kc = key_cache.data_ptr()
    assert value_cache.stride() == key_cache.stride() and key_cache.shape[1] == 16, key_cache.shape
    assert key_cache.dtype == torch.uint8 and key_cache.stride(3) == 1, (key_cache.dtype, key_cache.stride())
    return (
        key_cache.stride(1),
        value_cache.data_ptr() - kc,
        math.gcd(16, kc, *key_cache.stride()[:3]),
        torch.cuda.get_device_capability(key_cache.device)[0] >= 9,
    )


def _launch(kernel, grid, block, args, shared_mem=0):
    import cupy

    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):  # torch's stream: CUDA-graph capture
        kernel((grid,), (block,), args, shared_mem=shared_mem)


def decode_warps(qpk):
    """Up to four split-KV warps, fitting merge buffers beside the 32 KiB lookup table in 48 KiB shared memory."""
    return min(4, (48 - 32) * 1024 // (4 * qpk * (128 + 3)))


def reshape_and_cache_int4(key, value, key_cache, value_cache, slot_mapping, *, k_scale_cache, v_scale_cache):
    """Rotate K and encode K/V in one launch, one warp per (token, KV head)."""
    hkv = key.shape[1]
    assert key.shape == value.shape and key.shape[2] == 128, key.shape
    assert key.stride()[1:] == value.stride()[1:] == (128, 1) and key.dtype == value.dtype == torch.bfloat16
    assert slot_mapping.dtype == torch.int64 and slot_mapping.stride() == (1,) and len(slot_mapping) >= key.shape[0]
    u64, i64 = np.uint64, np.int64
    kernel, grid = _cuda("int4_kv_write", 1, hkv, *_layout(key_cache, value_cache)), key.shape[0] * hkv
    pointers = (u64(key.data_ptr()), u64(value.data_ptr()), u64(key_cache.data_ptr()), u64(slot_mapping.data_ptr()))
    strides = (i64(2 * key.stride(0)), i64(2 * value.stride(0)), i64(key_cache.stride(0)), i64(key_cache.stride(2)))
    _launch(kernel, grid, 32, pointers + strides)


# fmt: off
def unified_attention_int4(
    q, k_cache, v_cache, out, *, cu_seqlens_q, max_seqlen_q, seqused_k, max_seqlen_k, softmax_scale, window_size,
    block_table, softcap, sinks, alibi_slopes, use_alibi_sqrt, qq_bias, output_scale, mm_prefix_range, k_scale_cache,
    v_scale_cache, seq_threshold_3D=None, num_par_softmax_segments=None, softmax_segm_output=None,
    softmax_segm_max=None, softmax_segm_expsum=None,
):
    # fmt: on
    """Decode one-query sequences, rotating Q in the kernel; _forward supplies BF16 attention for longer queries.
    vLLM's unified_attention arguments: the scale caches are views into the packed cache (asserted), and the kernel
    splits the KV range itself, so the split-softmax ones go unused."""
    assert window_size[0] < 0 and not softcap and sinks is None and alibi_slopes is None and qq_bias is None
    assert output_scale is None and mm_prefix_range is None
    assert q.dtype == torch.bfloat16, f"int4_kv: the bf16 operands assume a BF16 model, not {q.dtype}"
    hkv, kc = k_cache.shape[2], k_cache.data_ptr()
    qpk, (slot, v_off, align, hopper) = q.shape[1] // hkv, _layout(k_cache, v_cache)
    assert qpk <= 8 and q.shape[2] == 128, q.shape
    assert k_scale_cache.data_ptr() == kc + v_off - 4 and v_scale_cache.data_ptr() == kc + 2 * v_off - 4
    assert q.stride()[1:] == out.stride()[1:] == (128, 1) and out.dtype == q.dtype and out.shape == q.shape
    assert block_table.dtype == seqused_k.dtype == cu_seqlens_q.dtype == torch.int32
    assert block_table.stride(1) == 1 and seqused_k.stride() == cu_seqlens_q.stride() == (1,)
    u64, i64 = np.uint64, np.int64
    warps = decode_warps(qpk)
    kernel = _cuda("int4_kv_decode", qpk, hkv, slot, v_off, align, hopper)
    grid, block = len(seqused_k) * hkv, 32 * warps
    pointers = (u64(q.data_ptr()), u64(out.data_ptr()), u64(kc), u64(block_table.data_ptr()))
    pointers += (u64(seqused_k.data_ptr()), u64(cu_seqlens_q.data_ptr()))
    strides = (i64(2 * q.stride(0)), i64(2 * out.stride(0)), i64(block_table.stride(0)), i64(k_cache.stride(0)))
    args = pointers + strides + (i64(k_cache.stride(2)), np.float32(softmax_scale))
    _launch(kernel, grid, block, args, shared_mem=4 * warps * qpk * (128 + 3))


def bf16_prefill(out, q, k, v, query_start_loc, seq_lens, max_query_len, softmax_scale):
    """Replace full-context prefill rows with BF16 attention; preserve decode rows and reject partial prefills."""
    from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    q_lens = query_start_loc.diff()
    prefill = seq_lens == q_lens
    torch._assert_async(((q_lens == 1) | prefill).all())
    full = flash_attn_varlen_func(
        q,
        k,
        v,
        max_seqlen_q=max_query_len,
        cu_seqlens_q=query_start_loc,
        max_seqlen_k=max_query_len,
        cu_seqlens_k=query_start_loc,
        softmax_scale=softmax_scale,
        causal=True,
        fa_version=get_flash_attn_version(),
    )
    token_prefill = torch.repeat_interleave(prefill, q_lens, output_size=q.shape[0])
    out.copy_(torch.where(token_prefill[:, None, None], full, out))


def _forward(
    self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None
):
    """Run vLLM forward; for INT4 mixed steps, overwrite prefill rows with BF16 attention."""
    _VLLM_FORWARD(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale)
    m = attn_metadata
    if m is not None and m.max_query_len > 1 and self._kv_quant_mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
        n = m.num_actual_tokens
        bf16_prefill(
            output[:n], query[:n], key[:n], value[:n], m.query_start_loc, m.seq_lens, m.max_query_len, self.scale
        )
    return output


def patch_vllm() -> None:
    """Patch INT4 writes/attention and restrict process-wide Triton graph support to single-token decode."""
    TritonAttentionImpl.forward = _forward
    # full CUDA graphs only for one-token decodes: a captured mixed batch would trip bf16_prefill's assert
    TritonAttentionMetadataBuilder._cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    ops.reshape_and_cache_int4 = reshape_and_cache_int4  # vLLM imports both at call time
    ops.unified_attention_int4 = unified_attention_int4
