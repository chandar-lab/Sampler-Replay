#!/bin/bash
# Train one config on the GPUs of this node in the project's environment (`uv sync`):
#
#   SCRATCH=/path/to/storage uv run --frozen bash run.sh <task>/<config> [hydra overrides...]
#   e.g. ... bash run.sh gsm8k/kv4_sc_adamw trainer.total_training_steps=10 'trainer.logger=[console]'
#
# Run it from a checkout that stays unchanged until the run ends: the code is imported from here.
set -euo pipefail
cd "$(dirname "$0")"
target=${1:?usage: run.sh <task>/<config> [hydra overrides...]}
shift

# The paths the configs read from the environment. Data: $SAMPLER_REPLAY_SCRATCH/data (README.md), models: $HF_HOME.
: "${SCRATCH:?set SCRATCH to a directory with room for data, models and checkpoints}"
export SAMPLER_REPLAY_SCRATCH="${SAMPLER_REPLAY_SCRATCH:-$SCRATCH/sampler-replay}"
export SAMPLER_REPLAY_CKPT_DIR="${SAMPLER_REPLAY_CKPT_DIR:-$SAMPLER_REPLAY_SCRATCH/checkpoints}"
export HF_HOME="${HF_HOME:-$SAMPLER_REPLAY_SCRATCH/hf_home}"
export SLURM_TMPDIR="${SLURM_TMPDIR:-/tmp/$USER}"  # node-local disk
export PYTHONPATH="$PWD"  # the vendored verl package is imported from here, not installed
# verl's workers refuse to start when Slurm sets these next to CUDA_VISIBLE_DEVICES
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES

# Kernels compiled at runtime (vLLM's torch.compile, Triton, FlashInfer, CuPy) are cached on node-local disk: engines
# that start together race on a shared cache.
export XDG_CACHE_HOME="$SLURM_TMPDIR/sampler_replay_cache"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME" CUPY_CACHE_DIR="$XDG_CACHE_HOME/cupy"
mkdir -p "$SAMPLER_REPLAY_CKPT_DIR" "$HF_HOME" "$XDG_CACHE_HOME"

# CUDA_HOME for those compiles: the venv's CUDA 13.0 wheels (pyproject.toml), given the layout the compilers expect
cu13="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13"
if [ -x "$cu13/bin/nvcc" ]; then
    export CUDA_HOME="$SLURM_TMPDIR/sampler_replay_cuda_home"
    if [ "$(readlink "$CUDA_HOME/bin" 2>/dev/null)" != "$cu13/bin" ]; then
        rm -rf "$CUDA_HOME"
        mkdir -p "$CUDA_HOME/lib64"
        for d in bin include nvvm; do ln -s "$cu13/$d" "$CUDA_HOME/$d"; done
        ln -s "$cu13"/lib/* "$CUDA_HOME/lib64/"
        ln -s "$cu13/lib/libcudart.so.13" "$CUDA_HOME/lib64/libcudart.so"
    fi
fi

echo "run.sh: code at $(git describe --always --dirty 2>/dev/null || echo 'an unknown commit') in $PWD"

job="${SLURM_JOB_ID:-local}"
# Replay files (verl/sampler_replay/replay.py, replay_dir) are node memory in /dev/shm, or on the node's disk in the configs that
# set SAMPLER_REPLAY_DIR: remove this run's when it ends, also on an error
trap 'rm -rf "/dev/shm/sampler_replay/$job"{,.wiped,.pool} "$SLURM_TMPDIR/sampler_replay/$job"{,.wiped,.pool}' EXIT
# Small outputs (the resolved config, W&B files) go to $SAMPLER_REPLAY_SCRATCH/runs; checkpoints to trainer.default_local_dir
run_dir="$SAMPLER_REPLAY_SCRATCH/runs/${SLURM_JOB_ID:-$$}"
mkdir -p "$run_dir"
export WANDB_DIR="$run_dir"

python -m verl.trainer.main_ppo \
    --config-path="$PWD/configs/$(dirname "$target")" --config-name="$(basename "$target")" \
    hydra.run.dir="$run_dir/hydra" trainer.nnodes=1 trainer.n_gpus_per_node="${NGPUS:-$(nvidia-smi -L | wc -l)}" "$@"
