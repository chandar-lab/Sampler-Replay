"""The quantized samplers' weight export: the presets verl's exporter (verl/utils/qat/compressed_tensors.py) takes
for the W8A8 linears, experts and head, the INT8 embedding rows and the INT4 weights, and the INT8 row grid it ships.
See docs/quantization.md.
"""

import torch

# verl's exporter presets: W8A8 linears/experts/head, INT8 embedding rows, Marlin INT4 weights; None: no ModelOpt QAT
# mode (the exporter maps each preset to one)
PRESETS = {"W8A8": None, "INT8_ROWS": None, "W4A16": None}


def int8_rows_scheme(targets: list[str]):
    """The INT8_ROWS preset: weight-only, one scale per row; no compressed-tensors preset has it."""
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

    return QuantizationScheme(targets=targets, weights=QuantizationArgs(num_bits=8, symmetric=True, strategy="channel"))


def exported_scale(weight: torch.Tensor, args, scale: torch.Tensor) -> torch.Tensor:
    """For 8-bit per-row weights, row_scales'; otherwise the exporter's scale."""
    from compressed_tensors.quantization import QuantizationStrategy

    if args.num_bits == 8 and args.strategy == QuantizationStrategy.CHANNEL:
        return row_scales(weight)
    return scale


def for_rollout(engine, named_weights):
    """The weights the sampler gets: unchanged, or, once verl set the engine a quantizer for a quantized sampler
    (set_rollout_weight_quantizer), quantized from the trainer's bf16 cast, not the fp32 masters."""
    quantizer = getattr(engine, "_rollout_weight_quantizer", None)
    if quantizer is None:
        return named_weights
    return quantizer((name, weight.to(torch.bfloat16)) for name, weight in named_weights)


def row_scales(w: torch.Tensor) -> torch.Tensor:
    """The INT8 grid's per-row fp32 scales, max(absmax, 1e-30) / 127; the exporter rounds w / scale half to even."""
    return w.abs().amax(-1, keepdim=True).float().clamp_min(1e-30) / 127
