# Sampler Replay

Sampler Replay records hidden states and logits from vLLM (the sampler) during rollout and replays them in the forward
pass of verl's FSDP engine (the trainer). Gradients still flow through the trainer's own operations.

1. [What is replayed](#1-what-is-replayed)
2. [Data flow](#2-data-flow): [recording](#21-recording-in-vllm), [files](#22-files-and-keys),
   [RAM or disk](#23-ram-or-disk), [reading](#24-reading-in-the-trainer), [deletion](#25-deletion), [cost](#26-cost)
3. [Switch and requirements](#3-switch-and-requirements)
4. [Partial rollouts in async RL](#4-partial-rollouts-in-async-rl)
5. [Limits](#5-limits)
6. [Code](#6-code)

## 1. What is replayed

`layers` replaces the input of every decoder layer and of the final norm with the sampler's, so each trainer layer runs
from the sampler's input and differences do not accumulate. `logits` replaces the trainer's logits with the ones the
sampler sampled from; its gradient with respect to the logits is that of full-vocabulary score centering. `final`
replaces the final norm's output, the input of the LM head. When the sampler's LM head is not quantized, the trainer's
head maps the replayed final state to the sampler's logits, so `layers` + `final` replays the logits without storing
them: 5 KiB per token instead of 297 KiB on Qwen3-4B. In synchronous Sokoban the sampled-token KL stays at the same
floor as with replayed logits, below 5e-8. Unlike `logits`, `final` does not carry verl's vocabulary mask.

The hook clones the trainer's tensor and overwrites the recorded rows under `torch.no_grad()`. This keeps the recorded
bits exactly, which adding a correction in floating point would not guarantee. The gradient passes through the clone
unchanged, and the substitution costs one copy, even for vocabulary-wide logits.

## 2. Data flow

![Streaming hidden-state replay in one RL step](../assets/streaming_replay.png)

A rollout batch can produce hundreds of GiB of states, so they live in node-local RAM or on local disk, never in GPU
memory. Only a file key travels with each trajectory through verl.

### 2.1 Recording in vLLM

- **Capture.** We reuse vLLM's auxiliary hidden-state outputs (built for EAGLE-3 speculative decoding) and turn them on
  for every layer before compilation and CUDA-graph capture, so the states come out of the ordinary forward pass.
  `layers` records the embedding output and, after each decoder layer, the BF16 sum of residual and layer output: the
  BF16 stream passed between layers, not a higher-precision value inside the norm. This needs the compile cache off
  (its key ignores the added outputs), vLLM's V1 model runner, and, with `layers`, vLLM's `native` fused add + RMSNorm
  without norm-quant fusion, since the fused kernels overwrite the embedding output in place.
- **Double buffer.** Each vLLM worker preallocates two GPU buffers. Generation fills one while a high-priority side
  stream copies the other to one of five pinned host buffers, in 64 MiB pieces so the step's sampled-token copy is not
  held up. Four writer threads sort the rows by request and position and write them with `pwritev`. Generation blocks
  only when all five pinned buffers are still being written, which bounds host staging memory. A GPU buffer holds one
  full scheduler step of layer rows (`max_num_batched_tokens`); with `logits`, as many sampled rows as fit in 512 MiB,
  at most `max_num_batched_tokens` and at least `max_num_seqs`. The GPU buffers sit in vLLM's weights memory pool, so
  memory profiling counts them and sleep releases them at the same address.
- **Positions.** Each request tracks the next position to record. Positions recomputed after a preemption are skipped,
  so the files keep the original forward pass. A step that starts past the next position would leave a gap and fails
  an assertion, so prefix caching must be off.
- **End of rollout.** Before vLLM sleeps, the worker flushes the last rows, waits for every write and closes the files.
  Validation requests are not recorded.
- **Logits.** With `logits`, sampling must be plain sampling at temperature 1: no truncation, penalties, logit bias,
  minimum length, `allowed_token_ids` or `bad_words` (asserted per request).

### 2.2 Files and keys

One BF16 file per trajectory and recorded field, one row per token position, `max_model_len` rows.

| File | Each row holds | Rows the trainer reads |
|---|---|---|
| `<key>.layers` | the input of every decoder layer, then of the final norm: one hidden-size vector each | every position but the last |
| `<key>.final` | the final norm's output: one hidden-size vector | from the last prompt position to the second-to-last position |
| `<key>.logits` | the logits sampled from: one vocabulary-size vector | from the last prompt position to the second-to-last position |

- Layer inputs are recorded at prompt positions too, because response states depend on them. The last position is
  never read, including the extra row asynchronous scheduling can write after a stop token.
- Recorded logits include verl's vocabulary mask.
- Files are created sparse: only written rows take storage. Fixed row offsets need no index, and any trainer rank can
  read any trajectory.
- Qwen3-4B: `layers` takes 185 KiB per token, `final` 5 KiB and `logits` 297 KiB per response token.

The key is `<root>/<run>/<uuid>`: `<root>` is `/dev/shm/sampler_replay` or `SAMPLER_REPLAY_DIR`, `<run>` is
`SLURM_JOB_ID` or `local`, and the UUID is fresh because request ids repeat. It goes into the request's `extra_args`,
comes back in the output's `extra_fields`, travels as the batch field `sampler_replay_key`, and TransferQueue keeps
it as a tag for deletion. Trajectories must be single-turn.

### 2.3 RAM or disk

The default is `/dev/shm`. For long rollouts, set `SAMPLER_REPLAY_DIR` to node-local disk, for example
`${oc.env:SLURM_TMPDIR}/sampler_replay` in Ray's `env_vars`. On four H100s with Qwen3-4B-Base, 256 responses of 4,096
tokens wrote 197 GiB per step, and generation and update on disk were within one second of RAM; at 8,192 tokens the disk
held 387 GiB per step.

**Pools on disk.** With new files every step, generation slowed down over a run on disk (Sokoban, 8k-token responses,
`[layers, final]`: 77–83 s per step for the first 19 steps, then 110–134 s). With `SAMPLER_REPLAY_DIR` set, each vLLM
worker therefore keeps pool files it never deletes, `<root>/<run>.pool/<pid>/<i>.<field>`. A trajectory's file is a
hard link to a pool file no other key links; deletion removes only the link, and the next trajectory rewrites the same
blocks in place. Generation then held 71–79 s. The pool grows to the most trajectories alive at once, about one step's
files, and stays for the run; `run.sh` removes it on exit if the root is `$SLURM_TMPDIR/sampler_replay`. A reused pool
file keeps old rows that are never read.

**Host memory.** The files in `/dev/shm`, the sampler's pinned buffers and the trainer's read buffers all take host
memory. Qwen3-30B-A3B with `[layers, final, logits]` and 128 responses per step: 77, 51 and 54 GiB.

**NUMA.** File pages and pinned buffers are interleaved over all NUMA nodes (`set_mempolicy`, asserted). Otherwise a few
hundred GB land on the nodes of the job's CPUs, and once those fill the kernel keeps evicting the processes' code pages,
which stalls them on page faults.

### 2.4 Reading in the trainer

- verl packs each micro-batch without padding; file rows map to packed rows in token order.
- **Read-ahead.** When a micro-batch starts, its rows are installed and the read of the next one begins: eight reader
  threads `preadv` into pinned buffers and a side stream copies them to the GPU, which the compute stream waits for.
  Only the first read is exposed, and the GPU holds replay rows for at most two micro-batches.
- **Read buffers.** One pinned buffer per field, its own `mmap` registered with `cudaHostRegister` at the exact size,
  reused and grown only after pending copies finish. PyTorch's pinned cache rounds sizes up to powers of two and keeps
  every earlier size.
- **Hooks.** Forward pre-hooks on the decoder layers and the final norm (`layers`), forward hooks on the final norm
  (`final`) and on the LM head (`logits`, ahead of FSDP2's post-forward hook). Gradient checkpointing recomputes with
  the same rows. The rows are released after the micro-batch loop, before vLLM wakes.
- **Loss.** REINFORCE in verl's bypass mode: old log-probs come from the sampler, with no extra trainer forward pass.
  The entropy is logged without gradient, so `entropy_coeff` must be 0.

### 2.5 Deletion

In synchronous training, after each step the run's directory is renamed and deleted by a background process, since
freeing a step's pages takes seconds; the next deletion and the exit wait for it. Async training deletes per
trajectory. Startup deletes leftovers, so concurrent runs need different `<run>` or root. `run.sh` cleans `/dev/shm` and
`$SLURM_TMPDIR` on exit.

### 2.6 Cost

On one H100, a Qwen3-4B Countdown profile recorded and replayed 12.1 GB of hidden states for 0.76 s on top of 8.8 s of
generation, forward and backward. On Sokoban with four H100s, 256 responses at the 8,192-token limit produce up to
370 GiB per step, and 600 steps took about 24.0 hours for both Sampler Replay and SC + TIS (three seeds).

## 3. Switch and requirements

```yaml
actor_rollout_ref:
  rollout:
    enable_prefix_caching: false
    custom:
      replay: [layers, final, logits]  # any non-empty subset
ray_kwargs:
  ray_init:
    runtime_env:
      env_vars:
        VLLM_USE_V2_MODEL_RUNNER: "0"
        VLLM_DISABLE_COMPILE_CACHE: "1"
```

Asserted:

- one node; `trainer.v1.trainer_mode` is `sync` or `colocate_async`; single-turn trajectories;
- sampler: `free_cache_engine: true`, tensor and pipeline parallel size 1, no speculative decoding, BF16 model and head
  dtypes even with quantized weights;
- `layers`: vLLM's `native` fused add + RMSNorm and `compilation_config.pass_config.fuse_norm_quant: false`;
- trainer: `use_remove_padding: true`, `use_fused_kernels: false`, Ulysses sequence parallel size 1, no reference
  policy, no critic, `entropy_coeff: 0`.

Not asserted: the FSDP actor; with `logits`, no structured outputs or engine-wide logits processors.

## 4. Partial rollouts in async RL

In `colocate_async` (async or pipeline RL), unfinished trajectories pause for a weight update and resume after it.
Before training, verl aborts them and vLLM sleeps, which finishes their writes; they keep their files. After the
update vLLM recomputes their KV cache under the new weights, but we do not record their prefix states again: the
resumed request reuses its key, `sampler_replay_from` points at its last sampled token that was not yet fed, the files
reopen without clearing, and recording continues from there. The trainer therefore replays prefix states from the old
weights while the sampler attended to a prefix recomputed with the new ones. Trained trajectories are deleted after
their update and evicted ones when they leave the buffer, so storage also holds in-flight rollouts. On checkpoint
resume, verl regenerates finished prompt groups too, since checkpoints hold no replay files. No provided config uses
this mode.

## 5. Limits

- File replay supports only the checked layout: sampler and trainer colocated on one node, one GPU per sampler replica
  (tensor and pipeline parallel size 1). Tensor-parallel samplers and multi-node replay are not supported.
- Async RL (§4) has not been tested in a real RL run. Keeping the old prefix states while vLLM recomputes the KV cache
  is a design choice we did not validate in training.

## 6. Code

- `verl/sampler_replay/replay.py`: capture, files and pools, trainer read-ahead and hooks, and deletion.
- `verl/sampler_replay/sampler.py`: rollout switches, worker patching, trajectory keys, and partial-rollout propagation.
