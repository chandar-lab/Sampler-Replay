# Quantized samplers

The sampler (vLLM) can run with INT8 or INT4 weights, INT8 activations and an INT4 KV cache. The trainer (verl's FSDP
engine) stays in BF16 and does not emulate any of it. At every weight sync the trainer's weights are quantized by
round-to-nearest with scales computed from the weights, so there is no calibration. Activations are quantized per token
during generation.

1. [Weights](#1-weights)
2. [Plain INT4 KV cache](#2-plain-int4-kv-cache)
3. [Packed INT4 KV cache](#3-packed-int4-kv-cache)
4. [Code](#4-code)

## 1. Weights

| Preset in `configs/quant/` | Quantized weights | Grid | vLLM kernels | Weight sync |
|---|---|---|---|---|
| `int8_layers.json` (W8A8) | attention and MLP projections | INT8, one scale per row | CUTLASS W8A8 | verl's refit |
| `int8.json` (W8A8) | linears, routed experts, head and embedding rows; not the router | INT8, one scale per row | CUTLASS W8A8, Triton W8A8 experts, INT8 embedding lookup | verl's refit |
| `int4.json` (W4A8) | attention and MLP projections | INT4, one scale per group of 128 inputs | Marlin with INT8 activations | vLLM's layerwise reload |

- Upstream verl quantizes rollout weights only from its Megatron engine. We add the hook to the FSDP engine; it
  quantizes the BF16 cast of the FP32 masters.
- Each weight row is stored as integers from −127 to 127 and one scale: the row's largest absolute value divided by
  127, as in score centering's JAX quantizer. compressed-tensors divides by 127.5, so we override its scale.
- W4A8 pins Marlin. On auto, vLLM picks Machete on H100, which runs W4A16 and ignores `VLLM_MARLIN_INPUT_DTYPE=int8`.
- Marlin keeps INT4 weights repacked, not in the checkpoint layout the trainer sends. Layerwise reload restores the
  checkpoint layout, collects each complete layer, reruns vLLM's weight processing on it and copies the result into the
  engine's original storage. A layer can span buckets and the transport reuses its buffer, so the receiver clones every
  incoming tensor.
- Rounded add + RMSNorm, on in every quantized-weight config: vLLM's fused add + RMSNorm normalizes the FP32 sum of
  residual and sublayer output but passes its BF16 rounding to the next layer. The patch normalizes the rounded sum,
  which is what the trainer normalizes and what replay records. Inductor fuses the round trip away unless
  `TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1` (asserted).

```yaml
actor_rollout_ref:
  rollout:
    load_format: dummy  # vLLM cannot load the BF16 checkpoint into quantized weights; the first sync fills them
    quantization:
      config_file: configs/quant/int8_layers.json  # or int8.json, int4.json
    engine_kwargs:
      vllm:
        linear_backend: cutlass  # int4.json: marlin
        moe_backend: triton  # int8.json: vLLM's INT8 MoE rejects verl's default, deep_gemm
    custom:
      rounded_add_norm: true
      layerwise_reload: true  # int4.json only
ray_kwargs:
  ray_init:
    runtime_env:
      env_vars:
        TORCHINDUCTOR_EMULATE_PRECISION_CASTS: "1"
        VLLM_MARLIN_INPUT_DTYPE: int8  # int4.json only
```

## 2. Plain INT4 KV cache

The Qwen3-30B-A3B INTELLECT-2 runs use score centering's KV quantizer (Marek and Ryabinin, arXiv 2609.20807). Keys
after RoPE and values are rounded per token and KV head to a symmetric INT4 grid: the scale is the largest absolute
value divided by 7, floored at 1e-9, in FP32, with rounding half to even. The rounded values are stored back in vLLM's
BF16 cache, with no rotation and no zero point, so nothing is saved in memory or time. The rounding sits just before
vLLM's attention call, so prefill also attends over rounded values. The JAX sampler (`kv_fake_quantize` in
`score-centering/models/quant.py`) behaves the same because it feeds even the prompt one token at a time.

```yaml
actor_rollout_ref:
  rollout:
    engine_kwargs:
      vllm:
        kv_cache_dtype: auto  # asserted
    custom:
      int4_kv_plain: true
```

## 3. Packed INT4 KV cache

The GSM8K, DAPO and Sokoban runs use the scheme of vLLM's `int4_per_token_head` cache: after RoPE, queries and keys
are rotated by a Hadamard matrix, as in QuaRot (Ashkboos et al., arXiv 2404.00456), and K and V are stored as
asymmetric 4-bit integers per token and KV head, two per byte. As in the KV4 baseline of KV4-RL (Park et al., arXiv
2610.14448), V is not rotated, the Hadamard has no random signs, and each vector stores an FP16 scale and offset; vLLM
rotates V too, with random signs, and hides its zero point in the scale. A token's K and V take 136 bytes per KV head
instead of 512 in BF16.

vLLM's Triton kernels for this cache reached 57% of BF16 FlashAttention-3 throughput on H100 (Qwen3-4B-Base, 64
requests of 8,192 tokens). We asked Claude to design new CUDA kernels (`int4_kv.cu`) that replace vLLM's write and
attention ops for `int4_per_token_head`; they reach 2.06x BF16 at that load. Their design:

- **Prefill stays BF16.** A prefill writes the packed cache but attends with BF16 FlashAttention over its own K and V,
  so the INT4 kernel only runs single-token decode, and full CUDA graphs cover those steps. A prefill must then hold
  the whole context, also after a preemption: prefix caching and chunked prefill must be off (asserted).
- **One program per sequence and KV head.** It decodes all query heads of the group, at most 8, as the 8 columns of
  BF16 tensor-core MMAs with FP32 accumulation. Up to four warps split the sequence's 16-token blocks and merge their
  online-softmax states at the end; normalization comes after the merge.
- **No dequantization pass.** Integers 0 to 15 are exact in BF16. Each cache byte indexes a 256-entry table of BF16
  pairs in shared memory, one copy per lane so that every lane reads its own bank, and the raw integers go straight
  into the MMA. The key scale and offset are applied once per token, to the score. For the value product, the softmax
  weights times the value scales are rounded once to BF16, and the value offsets contribute one scalar per query.
- **Rotation inside the kernels.** The write kernel rotates K with FP32 butterflies and quantizes K and V in one
  launch, one warp per token and KV head. The decode kernel rotates the query the same way and rounds it once to BF16.
  V is not rotated, so the output needs no inverse transform.
- **Memory.** K and V go from global memory straight to registers, with no shared-memory staging and no barrier in
  the loop, and the next block's loads overlap the current block's math. CuPy compiles each kernel at first use for
  the head counts, slot layout and GPU generation. On Hopper, V is loaded later in the block step (128 registers
  instead of 153), which fits four programs per SM instead of three.
- **Requirements** (asserted): BF16 operands, head size 128, at most 8 query heads per KV head; no sliding window,
  soft-capping, sinks, ALiBi, query bias, output scaling or multimodal prefix ranges.

```yaml
actor_rollout_ref:
  rollout:
    enable_prefix_caching: false
    enable_chunked_prefill: false  # vLLM then requires max_num_batched_tokens >= max_model_len
    engine_kwargs:
      vllm:
        kv_cache_dtype: int4_per_token_head
```

**Speed.** Output tokens per second per GPU, Qwen3-4B-Base, generation only, forced response lengths:

| GPU | Response tokens | Requests per GPU | BF16 | KV4 | W8A8 + KV4 | W4A8 + KV4 |
|---|---|---|---|---|---|---|
| A100 | 1k | 64 | 5,029 | 6,083 | 6,651 | 7,216 |
| A100 | 8k | 64 | 1,777 | 3,684 | 3,866 | 4,080 |
| A100 | 8k | 256 | 1,882 | 4,385 | 4,745 | 4,547 |
| H100 | 1k | 64 | 9,015 | 11,197 | 12,808 | 11,567 |
| H100 | 8k | 64 | 3,231 | 6,656 | 7,167 | 6,732 |
| H100 | 8k | 256 | 3,526 | 8,062 | 8,478 | 7,575 |

KV4 keeps BF16 weights. BF16 runs FlashInfer on A100 and FlashAttention-3 on H100. Medians of 3 runs at 64 requests and
2 at 256. Part of the gain is fewer preemptions when the BF16 cache cannot hold the same requests.

## 4. Code

- `verl/sampler_replay/quant.py`: export presets and INT8 row scales.
- `verl/sampler_replay/int4_kv.py`, `int4_kv.cu`: packed INT4 KV cache, write and decode kernels, BF16 prefill.
- `verl/sampler_replay/int4_kv_plain.py`: plain INT4 KV rounding.
- `verl/sampler_replay/add_norm.py`: rounded add + RMSNorm.
- `verl/sampler_replay/sampler.py`: `rollout.custom` switches, worker patches, layerwise reload.
- `configs/quant/`: the three presets.
- Hooks in verl: `verl/utils/qat/compressed_tensors.py` (presets, INT8 row scales),
  `verl/workers/engine/fsdp/transformer_impl.py` (quantized weights from the FSDP engine),
  `verl/workers/rollout/vllm_rollout/utils.py` (worker patches, layerwise reload).
