"""Rollout integration; replay and vLLM imports are deferred until their feature functions run.

rollout.custom enables replay, rounded_add_norm, layerwise_reload and int4_kv_plain.
The server exports worker environment flags; workers install patches before loading the model.
kv_cache_dtype: int4_per_token_head selects the INT4 cache independently.
Replay keys travel from flagged requests through extra_args, extra_fields, batch fields and TransferQueue tags.
"""

import os
import uuid


def export_switches(config) -> None:
    """Validate enabled features and export worker flags; existing environment variables are never cleared."""
    custom = config.custom or {}
    if custom.get("replay"):
        from verl.sampler_replay.replay import FIELDS

        assert set(custom["replay"]) <= set(FIELDS), f"replay: a subset of {FIELDS}, not {custom['replay']}"
        assert not config.enable_prefix_caching, "replay needs every request to compute its own prompt"
        assert os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "0", "replay patches vLLM's V1 model runner"
        assert os.environ.get("VLLM_DISABLE_COMPILE_CACHE") == "1", "replay changes the compiled graph's outputs"
        assert config.free_cache_engine, "replay: vLLM's sleep waits for the last rows to reach the files"
        os.environ["SAMPLER_REPLAY"] = ",".join(custom["replay"])
    if custom.get("rounded_add_norm"):
        flag = os.environ.get("TORCHINDUCTOR_EMULATE_PRECISION_CASTS")
        assert flag == "1", "rounded_add_norm: without the flag Inductor fuses the rounding away"
        os.environ["SAMPLER_REPLAY_ROUNDED_ADD_NORM"] = "1"
    if custom.get("layerwise_reload"):
        os.environ["SAMPLER_REPLAY_LAYERWISE_RELOAD"] = "1"
    if custom.get("int4_kv_plain"):
        os.environ["SAMPLER_REPLAY_INT4_KV_PLAIN"] = "1"


def patch_worker(vllm_config) -> None:
    if os.environ.get("SAMPLER_REPLAY"):
        from verl.sampler_replay import replay

        replay.patch_vllm()
    if os.environ.get("SAMPLER_REPLAY_ROUNDED_ADD_NORM"):
        from verl.sampler_replay import add_norm

        add_norm.patch_vllm()
    if vllm_config.cache_config.cache_dtype == "int4_per_token_head":
        from verl.sampler_replay import int4_kv

        chunked = vllm_config.scheduler_config.enable_chunked_prefill
        assert not (chunked or vllm_config.cache_config.enable_prefix_caching), (
            "int4_kv: a prefill takes BF16 attention over its own K/V, so it must hold its whole context"
        )
        int4_kv.patch_vllm()
    if os.environ.get("SAMPLER_REPLAY_INT4_KV_PLAIN"):
        from verl.sampler_replay import int4_kv_plain

        assert vllm_config.cache_config.cache_dtype == "auto", "int4_kv_plain: K and V rounded into the BF16 cache"
        int4_kv_plain.patch_vllm()


def begin_layerwise_reload(worker) -> None:
    """Restore checkpoint layouts before receiving INT4 buckets; vLLM repacks each complete layer (Marlin)."""
    from vllm.model_executor.model_loader.reload import initialize_layerwise_reload

    from verl.utils.vllm.vllm_quant_utils import is_quantized_model

    assert is_quantized_model(worker.model_runner.vllm_config), "layerwise_reload: a quantized sampler"
    for model in worker._iter_all_models():
        initialize_layerwise_reload(model)


def own_if_layerwise(weights):
    """Layerwise reload retains bucket tensors after the IPC buffer may be reused: clone them into a list then;
    otherwise return the original weights object."""
    if not os.environ.get("SAMPLER_REPLAY_LAYERWISE_RELOAD"):
        return weights
    return [(name, tensor.clone()) for name, tensor in weights]


def end_layerwise_reload(worker) -> None:
    from vllm.model_executor.model_loader.reload import finalize_layerwise_reload

    for model, model_config in worker._iter_all_models_with_config():
        finalize_layerwise_reload(model, model_config)


# ---------------------------------------------------------------- a trajectory's replay key


def flag_request(sampling_params: dict, config, validate: bool) -> None:
    if (config.get("custom") or {}).get("replay") and not validate:
        sampling_params["sampler_replay"] = True


def request_key(sampling_params: dict):
    """Pop the replay parameters; return the request's file path prefix, or None. A flagged request without a key gets
    a fresh UUID (request ids repeat under full_determinism); key and start position are merged into extra_args."""
    key, start = sampling_params.pop("sampler_replay_key", None), sampling_params.pop("sampler_replay_from", 0)
    if sampling_params.pop("sampler_replay", False) and key is None:
        from verl.sampler_replay.replay import replay_dir

        key = os.path.join(replay_dir(), uuid.uuid4().hex)
    if key is not None:
        extra_args = sampling_params.get("extra_args") or {}
        sampling_params["extra_args"] = {**extra_args, "sampler_replay_key": key, "sampler_replay_from": start}
    return key


def check_sampling(sampling, key) -> None:
    """Check the listed SamplingParams restrictions when recording logits for replay."""
    if key is not None and "logits" in os.environ["SAMPLER_REPLAY"].split(","):
        sp = sampling
        used = (sp.temperature, sp.top_p, sp.top_k in (0, -1), sp.min_p, sp.presence_penalty, sp.frequency_penalty)
        used += (sp.repetition_penalty, sp.logit_bias, sp.allowed_token_ids, sp.bad_words, sp.min_tokens)
        assert used == (1, 1, True, 0, 0, 0, 1, None, None, [], 0), "logits replay: sampling from softmax(logits) only"


def key_to_fields(extra_fields: dict, key) -> None:
    if key is not None:
        extra_fields["sampler_replay_key"] = key


def resume_key(output, final_output, sampling_params: dict, prompt_len: int) -> None:
    """Resume into the same files from the last sampled-but-unfed token's position, or 0 if none was sampled."""
    if "sampler_replay_key" in output.extra_fields:
        key = output.extra_fields["sampler_replay_key"]
        final_output.extra_fields["sampler_replay_key"] = sampling_params["sampler_replay_key"] = key
        tokens = len(final_output.token_ids)
        sampling_params["sampler_replay_from"] = prompt_len + tokens - 1 if tokens else 0


def key_to_output(output: dict, extra_fields: dict, num_turns: int) -> None:
    if "sampler_replay_key" in extra_fields:
        assert num_turns <= 2, "replay records the one request of a single-turn trajectory"
        output["sampler_replay_key"] = extra_fields.pop("sampler_replay_key")


def key_to_tag(tag: dict, field) -> None:
    """Copy the replay key into the TransferQueue tag used for file deletion."""
    if "sampler_replay_key" in field:
        tag["sampler_replay_key"] = field["sampler_replay_key"]
