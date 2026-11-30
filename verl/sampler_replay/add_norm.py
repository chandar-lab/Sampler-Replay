"""vLLM's fused add + RMSNorm normalizes the unrounded fp32 residual sum but carries its bf16 rounding forward. This
patch normalizes the bf16 sum, the trainer's RMSNorm input. Enabled by rollout.custom.rounded_add_norm; requires
TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1 (asserted): Inductor otherwise fuses the bf16 round trip away.
"""


def rounded_add_norm(x, x_residual, weight, epsilon, variance_size=None):
    from vllm import ir

    x_residual = (x.float() + x_residual.float()).to(x.dtype)
    return ir.ops.rms_norm.impls["native"].impl_fn(x_residual, weight, epsilon, variance_size), x_residual


def patch_vllm() -> None:
    """In the process that compiles vLLM's model, before it does."""
    import torch._inductor.config
    from vllm import ir

    assert torch._inductor.config.emulate_precision_casts, "rounded_add_norm: TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1"
    ir.ops.fused_add_rms_norm.impls["native"].impl_fn = rounded_add_norm
