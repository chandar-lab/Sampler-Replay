# Score centering with sampler replay

The JAX trainer of the Qwen3-0.6B Countdown experiments:
[score-centering](https://github.com/martin-marek/score-centering) (commit 6484296) reduced to its RL trainer and the
Countdown environment. We add sampler replay, Activation Trust Weighting (ATW) and a KL to the sampler; with them off,
training computes what the original does. Runs are configured from YAML files in `configs/`.

## Sampler replay (`rl.replay`)

While it decodes, the sampler records states of its forward pass. The trainer's forward then takes those states as
values and keeps its own gradient, `h + (x - stop_gradient(x))` with `h` the sampler's recorded value and `x` the
trainer's: the sampler's values at those points, the trainer's backward. `rl.replay` lists what is replayed:

- `layers`: the residual stream entering every decoder layer and the final norm.
- `final`: the head input.
- `logits`: the sampler's full log-probs as the trainer's logits, which is exact score centering. Needs
  `sampler.vocab_logprobs=full`, no IS correction and `rl.sc=false`.

Code: `models/model.py` (`forward`), `models/sampling.py` (recording), `losses.py` (`loss_fn_rl`, `replay_logits`).

ATW (`rl.replay_atw_threshold`): `models/model.py` (`cosine`, `forward(atw=True)`), `losses.py` (`atw_weights`).

KL to the sampler (`rl.sampler_kl_coef`): `losses.py` (`loss_fn_rl`).

## Install and run

Python 3.13 and JAX on GPUs (the experiments ran on 4x 80 GB, some staleness runs on 4x 48 GB), in an environment of
its own:

    cd score-centering
    uv venv --python 3.13
    uv pip install -r requirements.txt "jax[cuda12]"
    .venv/bin/python train_rl.py config=configs/06b-wn0.05-pg-replay-layers-final-logits-atw0.1.yaml run.seed=0

`config=` loads an experiment file over the defaults in `train_rl.py`, and `key=value` arguments override it. The run
and its W&B id are named `<file stem>-seed<run.seed>`. Runs log to W&B online by default (`log.wandb_mode=offline` or
`disabled` to change it) and write to `./outputs`.
