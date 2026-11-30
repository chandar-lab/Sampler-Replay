"""Fixed-batch autoregressive sampling with a KV cache."""
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P, reshard

from models import topk


class SamplingState(NamedTuple):
    position: int
    key: jax.Array
    tokens: jax.Array
    kv: list
    done: jax.Array
    token_logprobs: jax.Array
    vocab_logprobs: jax.Array | None
    head: topk.Carry | None
    hidden: dict  # recorded forward states, [..., B, T, D] each


def _step(state, forward, weights, prompt_lengths, eos_id):
    key, sample_key = jax.random.split(state.key)
    positions = reshard(jnp.full((state.tokens.shape[0], 1), state.position), P("data", None))
    # Finished slots decode padding: mask them out of the MoE dispatch so they cost no expert flops or gather traffic.
    logits, kv, *states = forward(state.tokens[:, state.position, None], weights, state.kv, positions, live=~state.done[:, None],
                                  record=bool(state.hidden))
    # Each position's states are written in place.
    hidden = {k: jax.lax.dynamic_update_slice_in_dim(h, reshard(states[0][k].astype(h.dtype), jax.typeof(h).sharding.spec),
                                                     state.position, h.ndim - 2) for k, h in state.hidden.items()}
    logits = logits[:, 0].astype(jnp.float32)
    logprobs = jax.nn.log_softmax(logits)
    sampled = jax.random.categorical(sample_key, logits)
    vocab_logprobs = state.vocab_logprobs
    if vocab_logprobs is not None:
        vocab_logprobs = vocab_logprobs.at[:, state.position].set(logprobs.astype(vocab_logprobs.dtype))
    head = state.head
    if head is not None:
        head = topk.observe(head, state.position, logprobs)

    buffered_token = state.tokens[:, state.position + 1]
    sampling = (~state.done) & (state.position + 1 >= prompt_lengths)
    next_token = jnp.where(sampling, sampled, buffered_token)
    tokens = state.tokens.at[:, state.position + 1].set(next_token)
    targets = reshard(jax.nn.one_hot(next_token, logits.shape[-1], dtype=jnp.float32),
                      jax.typeof(logprobs).sharding.spec)
    token_logprobs = state.token_logprobs.at[:, state.position].set(
        jnp.where(state.done, 0.0, (targets * logprobs).sum(-1)))
    done = state.done | (sampling & (sampled == eos_id))
    return SamplingState(state.position + 1, key, tokens, kv, done, token_logprobs, vocab_logprobs, head, hidden)


@partial(jax.jit, static_argnames=("forward", "init_kv", "vocab_size", "logprobs_dtype", "logprobs_topk", "record"))
def _generate(key, forward, init_kv, weights, tokens, prompt_lengths,
              eos_id, vocab_size, logprobs_dtype, logprobs_topk, record):
    batch_size, seq_len = tokens.shape
    kv = init_kv(batch_size, seq_len)
    # Recording buffers: one decode step's states at every position.
    step = jax.eval_shape(lambda: forward(tokens[:, :1], weights, kv, prompt_lengths[:, None], record=True)[2]) if record else {}
    state = SamplingState(
        position=0, key=key, tokens=reshard(tokens, P("data", None)), kv=kv,
        done=jnp.zeros(batch_size, bool, out_sharding=P("data")),
        token_logprobs=jnp.zeros((batch_size, seq_len), jnp.float32, out_sharding=P("data", None)),
        vocab_logprobs=None if logprobs_dtype is None else jnp.zeros(
            (batch_size, seq_len, vocab_size), logprobs_dtype, out_sharding=P("data", None, "model")),
        head=topk.init(batch_size, seq_len, vocab_size, logprobs_topk) if logprobs_topk else None,
        hidden={k: jnp.zeros((*s.shape[:-2], seq_len, s.shape[-1]), s.dtype,
                             out_sharding=P(*(None,) * (s.ndim - 3), ("data", "model"), None, None)) for k, s in step.items() if k in record})
    state = jax.lax.while_loop(lambda state: (state.position + 1 < seq_len) & (~state.done).any(),
                               lambda state: _step(state, forward, weights, prompt_lengths, eos_id), state)
    head_logprobs, head_ids = topk.finalize(state.head, state.position, seq_len) if logprobs_topk else (None, None)
    out = state.tokens, state.token_logprobs, state.vocab_logprobs, head_logprobs, head_ids
    return (*out, state.hidden) if record else out


def generate(key, model, weights, forward, init_kv, tokens, prompt_lengths, logprobs_dtype=None, logprobs_topk=0, record=()):
    """Fill a fixed token batch after each row's prompt and record the sampling
    distribution: per-token logprobs always, plus either the full [B, T, V]
    logprobs (logprobs_dtype) or the per-step top-k head (logprobs_topk), which
    is what score centering consumes at ~V/k the memory. record names forward
    states ("layers", "final") to keep at every decoded position, for replay in
    the trainer (0 at positions never decoded, which no loss token reads): they
    are then returned as a sixth value."""
    prompt_lengths = reshard(jnp.asarray(prompt_lengths, jnp.int32), P("data"))
    return _generate(reshard(key, P()), forward, init_kv, weights, tokens, prompt_lengths,
                     model.tokenizer.eos_token_id, model.config["vocab_size"], logprobs_dtype, logprobs_topk, tuple(record))
