"""Sampler/trainer alignment: see docs/replay.md and docs/quantization.md.
replay: recorded states/routing, ATW weights and the KL to the sampler; sampler: rollout configuration and replay-key
transport.
quant: the W8A8 / W4A8 weight export; int4_kv, int4_kv_plain: INT4 KV caches; add_norm: residual rounding.
Upstream integration points are marked # Sampler Replay.
"""
