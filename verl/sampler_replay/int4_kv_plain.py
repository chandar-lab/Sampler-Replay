"""The score-centering paper's INT4 KV cache in vLLM (rollout.custom.int4_kv_plain, kv_cache_dtype auto): every K (after
RoPE) and V written to the cache is rounded per (token, KV head) to a symmetric 4-bit grid, s = max(max|x| / 7, 1e-9),
x -> round(x / s) * s (half to even), and stored back in the cache's BF16 (score-centering/models/quant.py,
kv_fake_quantize with 4 bits). No rotation and no zero point, unlike int4_kv.py. vLLM's FlashAttention reads K and V
from the cache in prefill and decode alike, so every attention sees the rounded values, as the JAX sampler does, which
feeds even the prompt one token at a time."""

import torch


def round_int4(x: torch.Tensor, head_size: int) -> torch.Tensor:
    u = x.reshape(-1, head_size).float()
    scale = (u.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-9)
    return (torch.round(u / scale) * scale).to(x.dtype).reshape(x.shape)


def patch_vllm() -> None:
    """In the vLLM worker process, before the model is built and compiled."""
    from vllm.model_executor.layers.attention import Attention

    forward = Attention.forward

    def _forward(self, query, key, value, *args, **kwargs):
        return forward(
            self, query, round_int4(key, self.head_size), round_int4(value, self.head_size_v), *args, **kwargs
        )

    Attention.forward = _forward
