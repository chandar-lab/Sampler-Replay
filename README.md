<div align="center">

# Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards

<p>
  <a href="https://arxiv.org/abs/2611.41862"><b>Paper</b></a> •
  <a href="https://chandar-lab.github.io/Sampler-Replay/"><b>Blog</b></a> •
  <a href="#tldr"><b>TL;DR</b></a> •
  <a href="#usage"><b>Usage</b></a> •
  <a href="#codebase-overview"><b>Codebase</b></a> •
  <a href="#citation"><b>Citation</b></a>
</p>

</div>

## Table of Contents

- [Updates](#updates)
- [TL;DR](#tldr)
- [Usage](#usage)
  - [Install](#install)
  - [Data](#data)
  - [Run](#run)
- [Codebase Overview](#codebase-overview)
- [Citation](#citation)

## Updates

* November 2026: 🎉 We release our [paper](https://arxiv.org/abs/2611.41862), [blog post](https://chandar-lab.github.io/Sampler-Replay/) and codebase.

## TL;DR

Train-inference mismatch degrades RLVR, and current algorithms correct the trainer's gradient for the sampler's
off-policy rollouts. We argue that RLVR should train the sampler, the policy used at test time, with the trainer only
approximating the sampler's gradient. **Sampler Replay** replays the sampler's hidden states, logits and routing
decisions in the trainer's forward pass. It stabilizes training under quantization (weights, activations, KV cache),
weight perturbation and staleness, outperforming Score Centering, the special case that replays only the logits.

<p align="center">
  <img src="./assets/sampler_replay.png" width="100%"/>
</p>

## Usage

### Install

Python 3.12, torch 2.13 (CUDA 13.0), vLLM 0.29, transformers 5.12.

```bash
uv sync
```

verl is vendored in `verl/` at upstream commit `dc709af` and imported from the repository root, not installed.

### Data

```bash
export SCRATCH=/path/to/storage    # data, models and checkpoints go to $SCRATCH/sampler-replay
export SAMPLER_REPLAY_SCRATCH=$SCRATCH/sampler-replay PYTHONPATH=$PWD
export HF_HOME=$SAMPLER_REPLAY_SCRATCH/hf_home    # as run.sh
D=$SAMPLER_REPLAY_SCRATCH/data
uv run --frozen python tools/prepare_data.py gsm8k --out $D/gsm8k                    # gsm8k/kv4_*
uv run --frozen python tools/prepare_data.py gsm8k_drift --out $D/gsm8k_drift        # gsm8k/stale64_*
uv run --frozen python tools/prepare_data.py dapo_en --out $D/dapo_en                # qwen3-4b-base-math/
uv run --frozen python tools/prepare_data.py sokoban --out $D/sokoban_3box           # sokoban/
uv run --frozen python tools/prepare_data.py intellect_math --out $D/intellect_math  # intellect_math/, seeds 0-2
```

### Run

```bash
SCRATCH=/path/to/storage uv run --frozen bash run.sh gsm8k/kv4_replay_layers_final_logits_atw_adamw
```

`run.sh <task>/<config> [hydra overrides...]` trains `configs/<task>/<config>.yaml` on the node's GPUs and resumes from
its checkpoints; the override `actor_rollout_ref.rollout.seed=N` runs seed N. Runs log to W&B
(`uv run --frozen wandb login`), or add `'trainer.logger=[console]'`.

The paper's figures and their configs (Countdown runs with the JAX trainer in [`score-centering/`](score-centering/)):

- Figure 2: `score-centering/configs/06b-{int8,wn0.05}-{sc,tis-sc,pg-replay-layers-final-logits*}`,
  `configs/gsm8k/kv4_{sc,sc_tis,replay_*}_adamw`
- Figure 3: `configs/qwen3-4b-base-math/{w4a8,w8a8}_kv4_*`
- Figures 4 and 12: `configs/sokoban/w8a8_kv4_*`
- Figure 5: `configs/intellect_math/w8a8_kv4_*`
- Figure 6: `score-centering/configs/06b-stale64-*`, `configs/gsm8k/stale64_qwen35_*_b32`
- Figure 7: `score-centering/configs/06b-{int8,wn0.05}-{sc,tis-sc,pg-replay-logits,pg-replay-layers,pg-replay-layers-final-logits}`
- Figure 8: Figure 2's configs, plus `score-centering/configs/06b-{int8,wn0.05}-{sc,pg}-k3-1e-2`,
  `configs/gsm8k/kv4_{sc,reinforce}_k3r1e-4_adamw`
- Figure 13 (left): `configs/gsm8k/kv4_{sc,replay_layers_final_logits}_adamw`

## Codebase Overview

```bash
├── configs/              # one YAML per run: gsm8k/, qwen3-4b-base-math/, sokoban/, intellect_math/; quant/: samplers
├── docs/                 # the blog post (index.html, GitHub Pages); replay.md and quantization.md: how it works, design choices
├── score-centering/      # the JAX trainer of the Countdown experiments, with Sampler Replay and ATW
├── tools/                # data preparation
├── verl/                 # verl at upstream commit dc709af
│   └── sampler_replay/   # Sampler Replay
└── run.sh                # trains a config
```

The implementation is in [`verl/sampler_replay/`](verl/sampler_replay/):

| Module | What |
|---|---|
| [`replay.py`](verl/sampler_replay/replay.py) | recording in the vLLM worker, the replay files, the trainer's read-ahead and hooks, MoE routing replay, ATW |
| [`sampler.py`](verl/sampler_replay/sampler.py) | the rollout side: the `rollout.custom` switches for vLLM, a trajectory's replay key |
| [`quant.py`](verl/sampler_replay/quant.py) | the quantized samplers' weight export: presets and INT8 row scales for verl's exporter |
| [`int4_kv.py`](verl/sampler_replay/int4_kv.py), [`int4_kv.cu`](verl/sampler_replay/int4_kv.cu) | the INT4 KV cache: CUDA kernels behind vLLM's `int4_per_token_head` |
| [`int4_kv_plain.py`](verl/sampler_replay/int4_kv_plain.py) | the score centering paper's INT4 KV rounding, used by `intellect_math/` |
| [`add_norm.py`](verl/sampler_replay/add_norm.py) | vLLM's add + RMSNorm on the rounded residual stream |

Upstream verl files only call into it, each call marked `# Sampler Replay`: against upstream `dc709af`, 12 files have 51
lines added and 17 removed. Two reward functions sit beside verl's (`verl/utils/reward_score/intellect_math.py`,
`sokoban.py`). [docs/replay.md](docs/replay.md) and [docs/quantization.md](docs/quantization.md) explain the design.

<details>
<summary>Where verl calls into <code>verl/sampler_replay/</code></summary>

Calls from the vendored verl files into these modules are marked `# Sampler Replay`.

| Upstream file | The hook |
|---|---|
| `trainer/ppo/v1/trainer_base.py` | config checks and file cleanup at start and after each step; on resume, with replay, finished groups sampled again; the ATW threshold into the actor's batch |
| `workers/engine/fsdp/transformer_impl.py` | read-ahead, load and release of the recorded rows around the micro-batch loop; a quantized sampler's weights; the entropy without gradient |
| `workers/utils/losses.py` | the ATW weight on the advantages; the KL to the sampler in the policy loss |
| `workers/config/actor.py` | `sampler_kl_coef`, the weight of the KL to the sampler |
| `utils/qat/compressed_tensors.py` | the samplers' presets and INT8 row scales |
| `workers/rollout/vllm_rollout/{vllm_async_server.py,utils.py}` | the switches exported to vLLM's workers and installed there; the replay key of a request; INT4 weight sync |
| `workers/rollout/llm_server.py`, `experimental/agent_loop/agent_loop.py`, `trainer/ppo/v1/{agent_loop_tq.py,replay_buffer.py}` | the replay key along a trajectory's path |
| `trainer/main_ppo.py` | environment variables in Ray's `env_vars`; waiting for the last file deletion |

</details>

## Citation

```bibtex
@misc{aghajohari2026samplerreplay,
      title={Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards},
      author={Milad Aghajohari and Kamran Chitsaz and Sarath Chandar and Alessandro Sordoni and Michael Noukhovitch and Aaron Courville},
      year={2026},
      eprint={2611.41862},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.41862},
}
```
