"""Replay sampler values with trainer gradients; see docs/replay.md.
rollout.custom.replay selects bf16 files keyed by trajectory (sampler_replay_key); L decoder layers, hidden width d,
vocabulary V:
    .layers [max_model_len, L+1, d]: decoder inputs and final-norm input, at every computed position.
    .final  [max_model_len, d]: final-norm output at sampling positions.
    .logits [max_model_len, V]: logits at sampling positions.
Hooks overwrite cloned tensors outside autograd, retaining the trainer's gradient.
MoE routing replay (rollout.enable_rollout_routing_replay) uses routed_experts instead of files.
Run without python -O: assertions validate the run.
"""

import atexit
import ctypes
import math
import mmap
import os
import shutil
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric
from verl.workers.utils.padding import no_padding_2_padding

FIELDS = ("layers", "final", "logits")

# ---------------------------------------------------------------- Run lifecycle: what verl's trainer calls


def start(trainer) -> None:
    check_config(trainer)
    wipe()


def check_config(trainer) -> None:
    """Validate replay, ATW, sampler KL and logged entropy requirements."""
    config = trainer.config
    rollout, actor = config.actor_rollout_ref.rollout, config.actor_rollout_ref.actor
    assert not actor.entropy_coeff, "the FSDP engine computes the entropy without gradient, to log it"
    files = (rollout.get("custom") or {}).get("replay")
    if files:
        assert trainer.trainer_mode in ("sync", "colocate_async") and config.trainer.nnodes == 1, (
            "replay: trainer_mode sync or colocate_async, one node"
        )
    tau = (rollout.get("custom") or {}).get("atw_threshold")
    if tau is not None:  # ATW's distance is measured on the swapped layers
        tiny = torch.finfo(torch.float32).tiny  # distance / tau is computed in fp32
        assert tiny <= tau < math.inf, f"atw: tau in [{tiny:g}, inf), not {tau}"
        assert files and "layers" in files, "atw: on replayed layers"
        loss = actor.policy_loss
        assert (
            actor.strategy in ("fsdp", "fsdp2")
            and config.algorithm.rollout_correction.bypass_mode
            and (loss.loss_mode == "bypass_mode" and loss.rollout_correction.loss_type == "reinforce")
        ), "atw: weights the advantages, a per-token loss weight in bypass mode's REINFORCE (the FSDP engine's)"
    assert not actor.get("sampler_kl_coef") or config.algorithm.rollout_correction.bypass_mode, (
        "sampler_kl_coef: the KL to the sampler reads its log-probs as old_log_prob (bypass mode)"
    )
    if files or (rollout.enable_rollout_routing_replay and actor.strategy in ("fsdp", "fsdp2")):
        assert not trainer.use_reference_policy and not trainer.use_critic, (
            "replay: only the actor's forward is replayed"
        )
        model, fsdp = config.actor_rollout_ref.model, actor.fsdp_config
        assert model.use_remove_padding and not model.use_fused_kernels and fsdp.ulysses_sequence_parallel_size == 1, (
            "replay: the hooks index the packed (1, nnz) input and hook lm_head"
        )


def step_trained(trainer_mode: str, tags) -> None:
    """Delete trained trajectories' files; sync deletes all, colocate_async preserves unfinished trajectories."""
    if trainer_mode == "sync":
        wipe()
    else:
        delete_tagged(tags)


def reissue_on_resume(config, tag) -> bool:
    """verl's prompt groups to regenerate on checkpoint resume: the pending and running ones, and with replay the
    finished ones too, whose replay files belonged to the previous job."""
    statuses = ["pending", "running"]
    if (config.actor_rollout_ref.rollout.get("custom") or {}).get("replay"):
        statuses.append("finished")
    return tag.get("is_prompt", False) and tag.get("status") in statuses


def batch_info(config) -> dict:
    """The run's ATW threshold for ``load``, which reads it from the batch the actor trains on."""
    custom = config.actor_rollout_ref.rollout.get("custom") or {}
    return {"sampler_replay_atw": custom.atw_threshold} if custom.get("atw_threshold") is not None else {}


# ---------------------------------------------------------------- The replay files

_WIPING: list = []  # the deletion of the last step's files, a child process running beside the next step


def replay_dir() -> str:
    """Shared node-local job directory; SAMPLER_REPLAY_DIR defaults to /dev/shm/sampler_replay."""
    root = os.environ.get("SAMPLER_REPLAY_DIR", "/dev/shm/sampler_replay")
    return f"{root}/{os.environ.get('SLURM_JOB_ID', 'local')}"


def wipe() -> None:
    """Rename the replay directory aside; a child process deletes it, as freeing a step's tmpfs pages takes seconds."""
    wait_wipe()
    old = f"{replay_dir()}.wiped"
    if os.path.isdir(old):  # a crashed run's
        shutil.rmtree(old)
    if os.path.isdir(replay_dir()):
        os.rename(replay_dir(), old)
        _WIPING.append(subprocess.Popen(["rm", "-rf", old]))


def delete(keys) -> None:
    """Delete only these trajectories' files, asynchronously after the previous deletion finishes."""
    wait_wipe()
    paths = [f"{key}.{field}" for key in keys for field in FIELDS]
    if paths:
        _WIPING.append(subprocess.Popen(["rm", "-f", *paths]))


def delete_tagged(tags) -> None:
    delete([tag["sampler_replay_key"] for tag in tags if "sampler_replay_key" in tag])


def wait_wipe() -> None:
    """Wait for deletion; the trainer must call before Ray kills its children, ahead of atexit."""
    while _WIPING:
        status = _WIPING.pop().wait()
        assert status == 0, "replay: deleting the last step's files failed"


atexit.register(wait_wipe)


def interleave() -> None:
    """Spread this thread's later allocations, and those of the threads it starts, over every NUMA node (x86-64).
    Otherwise the files' tmpfs pages and the pinned buffers, a few hundred GB, go to the nodes of the job's CPUs, and
    once those are full the kernel keeps evicting the processes' code pages there."""
    every_node = ctypes.c_ulong(2**64 - 1)
    # syscall 238 = set_mempolicy, mode 3 = MPOL_INTERLEAVE
    status = ctypes.CDLL(None).syscall(
        ctypes.c_long(238), ctypes.c_long(3), ctypes.byref(every_node), ctypes.c_ulong(64)
    )
    assert status == 0, "replay: set_mempolicy failed"


def _numpy(t: torch.Tensor) -> np.ndarray:
    """The tensor's bytes as a numpy array (numpy has no bf16), a buffer for os.pwritev and os.preadv."""
    return t.view(torch.int16).numpy()


def _move(op, fd, buffers, offset) -> None:
    """os.pwritev or os.preadv of buffers consecutive in the file, resumed: a call takes 1024 buffers and < 2 GiB."""
    views, i = [memoryview(b).cast("B") for b in buffers if b.nbytes], 0
    while i < len(views):
        n = op(fd, views[i : i + 1024], offset)
        assert n > 0, f"replay: {op.__name__} moved nothing at {offset}"
        offset += n
        while i < len(views) and n >= len(views[i]):
            n -= len(views[i])
            i += 1
        if n:
            views[i] = views[i][n:]


# ---------------------------------------------------------------- Recording: the vLLM worker
# vLLM stages rows in a two-half GPU ring, then copies filled halves to pinned host slots.
# Writers drain slots to files; generation waits only when all slots are busy. Sleep drains pending writes.
# Recomputed positions are skipped within a segment; resumed segments preserve positions below sampler_replay_from.

SLOTS, WRITERS = 5, 4  # pinned host copies of a ring half, and the threads that write them to the files
COPY_BYTES = 64 << 20  # device-to-host copies go in pieces, so each step's small sampled-token copy is not held up long
_RING = SimpleNamespace()  # this vLLM worker's ring and the requests it records (_allocate, _reset); one per process


def patch_vllm() -> None:
    """Patch the vLLM V1 worker before model load; replay requires the compile cache disabled."""
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    if getattr(GPUModelRunner, "_sampler_replay", False):
        return
    fields = os.environ["SAMPLER_REPLAY"].split(",")  # checked by sampler.export_switches
    load_model, execute_model, sleep = GPUModelRunner.load_model, GPUModelRunner.execute_model, Worker.sleep

    def _load_model(self, *args, **kwargs):
        interleave()  # before the ring's pinned slots; the writers start from this thread
        load_model(self, *args, **kwargs)
        # One worker per request (TP 1), one sampled row per request and step, and files that hold the values exactly.
        assert self.parallel_config.tensor_parallel_size == self.parallel_config.pipeline_parallel_size == 1
        assert self.speculative_config is None
        assert self.model_config.dtype == self.model_config.head_dtype == torch.bfloat16
        if "layers" in fields:  # set before warm-up and CUDA-graph capture, so the states are graph outputs
            # Preserve the embedding output: fused add-norm and norm-quant would overwrite it.
            assert self.vllm_config.kernel_config.ir_op_priority.fused_add_rms_norm[0] == "native"
            assert not self.vllm_config.compilation_config.pass_config.fuse_norm_quant
            self.use_aux_hidden_state_outputs = True
            layers = self.model_config.hf_text_config.num_hidden_layers
            self.model.set_aux_hidden_state_layers(tuple(range(layers + 1)))
        # The weights pool counts the ring in profiling and releases it on level-2 sleep, preserving its address.
        _allocate(self, fields)

    def _execute_model(self, scheduler_output, *args, **kwargs):
        out = execute_model(self, scheduler_output, *args, **kwargs)
        if self.execute_model_state is not None:
            _capture(self, fields)
        return out

    def _sleep(self, *args, **kwargs):
        drain()  # every request is done; the trainer reads the files once vLLM sleeps
        return sleep(self, *args, **kwargs)

    GPUModelRunner.load_model, GPUModelRunner.execute_model, Worker.sleep = _load_model, _execute_model, _sleep
    GPUModelRunner._sampler_replay = True


def _allocate(runner, fields) -> None:
    """Allocate two GPU halves and SLOTS pinned copies; size for a full layer step and bounded sampled rows."""
    config, device = runner.model_config, torch.device(runner.device)
    rows, d, vocab = runner.scheduler_config.max_num_batched_tokens, config.get_hidden_size(), config.get_vocab_size()
    samples = rows
    if "logits" in fields:  # vocabulary-wide rows: 512 MiB a half, or one per running request if more
        samples = max(runner.scheduler_config.max_num_seqs, min(rows, (1 << 29) // (2 * vocab)))
    trailing = {"layers": (config.hf_text_config.num_hidden_layers + 1, d), "final": (d,), "logits": (vocab,)}
    shapes = {f: (rows if f == "layers" else samples, *trailing[f]) for f in fields}
    cuda = device.type == "cuda"
    pinned = {f: [torch.empty(shapes[f], dtype=torch.bfloat16, pin_memory=cuda) for _ in range(SLOTS)] for f in fields}
    vars(_RING).clear()  # a second allocation releases the first ring before it takes GPU memory
    vars(_RING).update(
        fields=fields,
        layer_capacity=rows,  # a half's rows of `layers`
        sample_capacity=samples,  # and of `final` and `logits`
        max_len=config.max_model_len,
        device=device,
        row_bytes={f: 2 * math.prod(trailing[f]) for f in fields},
        gpu={f: torch.empty((2, *shapes[f]), dtype=torch.bfloat16, device=device) for f in fields},
        pinned=pinned,
        host={f: [_numpy(t) for t in pinned[f]] for f in fields},
        free=list(range(SLOTS)),  # the pinned slots no writer holds
        pending=deque(),  # (a writer's future, its slot), oldest first
        writers=None,
        stream=torch.cuda.Stream(device, priority=-1) if cuda else None,  # the side stream of the copies to the host
    )
    _reset()


def _reset() -> None:
    """A new generation: no request yet, both halves empty."""
    vars(_RING).update(
        index={},  # request id -> its number in this generation (-1: not recorded)
        fds=[],  # per request number, its open files
        next_position=np.zeros(0, np.int64),  # per request number; earlier positions are written or queued
        half=0,  # the half being filled
        layer_rows=0,  # the rows used in it
        sample_rows=0,
        layer_tables=[],  # per step, an int array of (request number, file position, rows, ring row)
        sample_tables=[],
        copy_events=[None, None],  # per half, the event that ends its last copy to the host
    )


def _capture(runner, fields) -> None:
    """Stage newly computed positions and write tables; flush first if full, waiting if every host slot is busy."""
    ring, state, num_reqs = _RING, runner.execute_model_state, runner.input_batch.num_reqs
    req_ids = runner.input_batch.req_ids[:num_reqs]
    numbers = np.array([ring.index[r] if r in ring.index else _register(runner, r) for r in req_ids], dtype=np.int64)
    kept = np.flatnonzero(numbers >= 0)  # step indices; numbers holds generation-local request numbers
    if not len(kept):  # e.g. a validation step: nothing is recorded
        return
    bounds = runner.query_start_loc.np[: num_reqs + 1]  # request i's rows of the step: bounds[i] .. bounds[i + 1]
    starts, counts, n = runner.input_batch.num_computed_tokens_cpu[:num_reqs], np.diff(bounds), int(bounds[-1])
    # Positions below `recorded` are taken already; a step starting past it (a prefix-cache hit) would leave a gap.
    recorded = ring.next_position[numbers[kept]]
    gap = np.flatnonzero(starts[kept] > recorded)
    assert not len(gap), (
        f"replay: request {req_ids[kept[gap[0]]]} computes from {starts[kept[gap[0]]]}, "
        f"recorded up to {recorded[gap[0]]}"
    )
    skip = np.minimum(recorded - starts[kept], counts[kept])  # its leading rows recompute recorded positions
    new = skip < counts[kept]  # the step's last position is new, so is the token sampled there
    ring.next_position[numbers[kept]] = np.maximum(recorded, starts[kept] + counts[kept])
    full = ring.sample_rows + num_reqs > ring.sample_capacity
    if ("layers" in fields and ring.layer_rows + n > ring.layer_capacity) or full:
        _flush()
    half, layer_row, sample_row, gpu = ring.half, ring.layer_rows, ring.sample_rows, ring.gpu  # after the flush
    if "layers" in fields:  # rows ordered by request, as the step's tokens
        torch.stack([a[:n] for a in state.aux_hidden_states], dim=1, out=gpu["layers"][half, layer_row : layer_row + n])
    if "final" in fields:  # one row per request: its last scheduled token
        gpu["final"][half, sample_row : sample_row + num_reqs].copy_(state.sample_hidden_states[:num_reqs])
    if "logits" in fields:
        gpu["logits"][half, sample_row : sample_row + num_reqs].copy_(state.logits[:num_reqs])
    sampled = kept[new & ~runner.discard_request_mask.np[kept]]  # mid-prefill requests sample nothing this step
    table = [numbers[kept], starts[kept] + skip, counts[kept] - skip, layer_row + bounds[kept] + skip]
    ring.layer_tables.append(np.stack(table, axis=1)[new])
    table = [numbers[sampled], starts[sampled] + counts[sampled] - 1, np.ones_like(sampled), sample_row + sampled]
    ring.sample_tables.append(np.stack(table, axis=1))
    ring.layer_rows, ring.sample_rows = layer_row + n, sample_row + num_reqs


def _register(runner, req_id) -> int:
    """Register a request and its files (-1 if unrecorded); resumed files retain positions below sampler_replay_from."""
    ring, args = _RING, runner.requests[req_id].sampling_params.extra_args or {}
    key = args.get("sampler_replay_key")
    if key is not None:
        os.makedirs(os.path.dirname(key), exist_ok=True)
        if "SAMPLER_REPLAY_DIR" in os.environ and not os.path.exists(f"{key}.{ring.fields[0]}"):
            _link_pool(key)
        fds = {f: os.open(f"{key}.{f}", os.O_WRONLY | os.O_CREAT, 0o644) for f in ring.fields}
        for f, fd in fds.items():
            # sparse when new: the file system holds only the rows written; a reused pool file keeps rows no one reads
            os.ftruncate(fd, ring.max_len * ring.row_bytes[f])
        ring.fds.append(fds)
        ring.next_position = np.append(ring.next_position, args.get("sampler_replay_from", 0))
    ring.index[req_id] = len(ring.fds) - 1 if key is not None else -1
    return ring.index[req_id]


def _link_pool(key) -> None:
    """On disk, a request's files are hard links to this worker's pool files that no other key links: deleting a step's
    files only unlinks them, and the next step rewrites the same blocks in place."""
    pool, first = f"{replay_dir()}.pool/{os.getpid()}", _RING.fields[0]
    os.makedirs(pool, exist_ok=True)
    i = 0
    while os.path.exists(f"{pool}/{i}.{first}") and os.stat(f"{pool}/{i}.{first}").st_nlink > 1:
        i += 1
    for f in _RING.fields:
        os.close(os.open(f"{pool}/{i}.{f}", os.O_WRONLY | os.O_CREAT, 0o644))
        os.link(f"{pool}/{i}.{f}", f"{key}.{f}")


def _flush() -> None:
    """Copy the current half to a free host slot and submit writing; wait before reusing a busy slot or GPU half."""
    ring = _RING
    half, layer_rows, sample_rows, stream = ring.half, ring.layer_rows, ring.sample_rows, ring.stream
    if not ring.layer_tables:
        return
    if not ring.free:
        future, slot = ring.pending.popleft()
        future.result()
        ring.free.append(slot)
    slot, event = ring.free.pop(), None
    if stream is not None:
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        for field, gpu in ring.gpu.items():
            rows = layer_rows if field == "layers" else sample_rows
            piece = max(1, COPY_BYTES // ring.row_bytes[field])
            for i in range(0, rows, piece):
                j = min(rows, i + piece)
                ring.pinned[field][slot][i:j].copy_(gpu[half, i:j], non_blocking=True)
        if stream is not None:
            event = torch.cuda.Event(blocking=True)
            event.record(stream)
    if ring.writers is None:  # started after CUDA-graph capture; each thread's CUDA calls go to its current device
        cuda = stream is not None
        ring.writers = ThreadPoolExecutor(
            WRITERS, initializer=torch.cuda.set_device if cuda else None, initargs=(ring.device,) if cuda else ()
        )
    future = ring.writers.submit(
        _write, slot, event, np.concatenate(ring.layer_tables), np.concatenate(ring.sample_tables)
    )
    ring.pending.append((future, slot))
    ring.copy_events[half] = event
    vars(ring).update(half=1 - half, layer_rows=0, sample_rows=0, layer_tables=[], sample_tables=[])
    if ring.copy_events[1 - half] is not None:
        torch.cuda.current_stream().wait_event(ring.copy_events[1 - half])


def _write(slot, event, layer_table, sample_table) -> None:
    """Gather each request's consecutive rows (asserted) into _move calls, one per field."""
    if event is not None:
        event.synchronize()
    ring = _RING
    for field in ring.fields:
        table = layer_table if field == "layers" else sample_table
        host, size = ring.host[field][slot], ring.row_bytes[field]
        table = table[np.lexsort((table[:, 1], table[:, 0]))]  # by request, then position
        for req in np.split(table, np.flatnonzero(np.diff(table[:, 0])) + 1):
            if not len(req):
                continue
            assert (req[1:, 1] == req[:-1, 1] + req[:-1, 2]).all(), f"replay: positions of request {req[0, 0]} skip"
            fd, buffers = ring.fds[req[0, 0]][field], [host[row : row + n] for _, _, n, row in req]
            _move(os.pwritev, fd, buffers, int(req[0, 1]) * size)


def drain() -> None:
    """Flush, finish writes, close files and reset; tolerate an unallocated or unused ring."""
    ring = _RING
    if not vars(ring):  # no ring yet
        return
    if ring.fds:
        _flush()
        while ring.pending:
            future, slot = ring.pending.popleft()
            future.result()
            ring.free.append(slot)
        for fds in ring.fds:
            for fd in fds.values():
                os.close(fd)
    _reset()


# ---------------------------------------------------------------- Training: the trainer
# prefetch starts the first read; load installs its rows and reads ahead while this micro-batch trains.

READERS = 8  # threads that read a micro-batch's files
_STATE: dict = {}  # the current micro-batch, for the hooks: field -> (packed rows, values), and routing, atw
_PLAN: deque = deque()  # the micro-batches still to read, in the engine's order
_NEXT: deque = deque()  # the read in flight: the next micro-batch's rows
_LAYOUT: dict = {}  # the trainer's device, each field's row shape, the copy stream, the last read's copies
_HOST: dict[str, torch.Tensor] = {}  # the trainer's read buffer of each field (_read_buffer)
_FETCH, _READ = ThreadPoolExecutor(1), ThreadPoolExecutor(READERS)


def prefetch(micro_batches, module) -> None:
    clear()
    if "sampler_replay_key" not in micro_batches[0].keys():
        return
    interleave()  # before the readers' pinned buffers; also the offload's copies, made later in this thread
    d = module.config.get_text_config().hidden_size
    # the buffers' device is the forward's: under FSDP2's offload_policy the parameters stay on the CPU
    device = next(module.buffers()).device
    layers, vocab = len(_decoder(module).layers), module.lm_head.out_features
    _LAYOUT.update(device=device, trailing={"layers": (layers + 1, d), "final": (d,), "logits": (vocab,)})
    for mb in micro_batches:
        keys, lengths = list(mb["sampler_replay_key"]), mb["input_ids"].offsets().diff().tolist()
        _PLAN.append((keys, lengths, mb["response_mask"].offsets().diff().tolist()))
    _NEXT.append(_FETCH.submit(_fetch, _PLAN.popleft()))


def _fetch(plan):
    """Read layer positions 0..T-2 and sampled positions T-R-1..T-2 into packed rows (T tokens, R responses).
    Gather into pinned buffers, then copy to the GPU on a side stream."""
    keys, lengths, responses = plan
    device, trailing = _LAYOUT["device"], _LAYOUT["trailing"]
    fields = [f for f in FIELDS if os.path.exists(f"{keys[0]}.{f}")]
    assert fields, f"replay: no recorded files for {keys[0]}"
    starts, offsets = [t - r - 1 for t, r in zip(lengths, responses, strict=True)], np.cumsum([0, *lengths])
    rows = {
        "layers": np.concatenate([np.arange(o, o + t - 1) for o, t in zip(offsets, lengths, strict=False)]),
        "out": np.concatenate([np.arange(o + s, o + t - 1) for o, s, t in zip(offsets, starts, lengths, strict=False)]),
    }
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(device)
        if "copied" in _LAYOUT:
            _LAYOUT.pop("copied").synchronize()  # the last read's copies out of the buffers, before they are rewritten
    host, reads = {}, []
    for f in fields:
        first = [0] * len(keys) if f == "layers" else starts  # each sample's first recorded position
        n = np.array(lengths) - 1 - np.array(first)
        shape = (int(n.sum()), *trailing[f])
        if cuda:
            host[f] = _read_buffer(f, 2 * math.prod(shape)).view(torch.bfloat16).view(shape)
        else:
            host[f] = torch.empty(shape, dtype=torch.bfloat16)
        out, size, at = _numpy(host[f]), 2 * math.prod(trailing[f]), np.cumsum([0, *n])
        reads += [
            (f"{key}.{f}", p * size, out[a:b]) for key, p, a, b in zip(keys, first, at[:-1], at[1:], strict=False)
        ]
    list(_READ.map(_pread, *zip(*reads, strict=False)))
    index = {f: torch.from_numpy(rows["layers" if f == "layers" else "out"]) for f in fields}
    if not cuda:
        return keys, {f: (index[f], host[f]) for f in fields}, None
    if "stream" not in _LAYOUT:
        _LAYOUT["stream"] = torch.cuda.Stream(device)
    with torch.cuda.stream(_LAYOUT["stream"]):
        to_gpu = partial(torch.Tensor.to, device=device, non_blocking=True)
        state = {f: (to_gpu(index[f].pin_memory()), to_gpu(host[f])) for f in fields}
        ready = torch.cuda.Event()
        ready.record()
    _LAYOUT["copied"] = ready
    return keys, state, ready


def _read_buffer(field, nbytes) -> torch.Tensor:
    """Reuse/grow a field's cudaHostRegister buffer without PyTorch's power-of-two pinned-cache accumulation.
    The caller has waited for prior copies before this buffer is reused or replaced."""
    if field not in _HOST or _HOST[field].numel() < nbytes:
        cudart = torch.cuda.cudart()
        if field in _HOST:
            old = _HOST.pop(field)  # its last reference: dropping it unmaps the pages, so only after the unregister
            err = cudart.cudaHostUnregister(old.data_ptr())
            assert err == cudart.cudaError.success, f"replay: cudaHostUnregister failed: {err}"
            del old
        # Its own shared anonymous mapping: no overlapping registration, is_pinned() sees it, no fork copy-on-write.
        buffer = torch.frombuffer(mmap.mmap(-1, max(nbytes, 1)), dtype=torch.uint8)
        err = cudart.cudaHostRegister(buffer.data_ptr(), buffer.numel(), 0)
        assert err == cudart.cudaError.success, f"replay: cudaHostRegister of {buffer.numel()} bytes failed: {err}"
        _HOST[field] = buffer
        print(f"replay: {field} read buffer pinned at {buffer.numel() / 2**30:.2f} GiB")
    return _HOST[field][:nbytes]


def _pread(path, offset, out) -> None:
    fd = os.open(path, os.O_RDONLY)
    _move(os.preadv, fd, [out], offset)
    os.close(fd)


def load(micro_batch, module) -> None:
    """Install prefetched rows for packed (1, nnz) hooks; start a read if called outside the micro-batch loop."""
    _STATE.clear()
    if "sampler_replay_key" in micro_batch.keys():
        if not hasattr(module, "_sampler_replay_hooks"):
            _install(module)
        if not _NEXT:  # a forward outside the engine's micro-batch loop (a check, a test)
            prefetch([micro_batch], module)
        keys, state, ready = _NEXT.popleft().result()
        assert keys == list(micro_batch["sampler_replay_key"]), "replay: the micro-batch is not the one read ahead"
        if ready is not None:
            stream = torch.cuda.current_stream()
            stream.wait_event(ready)
            for tensor in [t for pair in state.values() for t in pair]:
                tensor.record_stream(stream)  # allocated on the side stream, read on this one until the backward
        _STATE.update(state)
        tau = tu.get_non_tensor_data(micro_batch, "sampler_replay_atw", None)
        if tau is not None:  # `atw_threshold`: each packed row's lowest layer cosine so far (inf: none), its layer
            n, device = len(micro_batch["input_ids"].values()), _STATE["layers"][0].device
            lowest, layer = torch.full((n,), math.inf, device=device), torch.zeros(n, dtype=torch.long, device=device)
            _STATE["atw"] = (tau, lowest, layer)
        if _PLAN:
            _NEXT.append(_FETCH.submit(_fetch, _PLAN.popleft()))
    if "routed_experts" in micro_batch.keys():  # after the files: a read started here clears _STATE first
        _load_routing(micro_batch, module)


def clear() -> None:
    """Release hook state and pending reads after backward, before vLLM wakes and needs the memory."""
    _STATE.clear()
    _PLAN.clear()
    while _NEXT:
        _NEXT.popleft().result()


def _decoder(module):
    """The text decoder: ``module.model``, or its ``language_model`` in a vision-language model."""
    return getattr(module.model, "language_model", module.model)


def _install(module) -> None:
    """Hook decoder inputs, final-norm input/output and logits; the same rows serve checkpoint recomputation."""
    decoder = _decoder(module)
    for i, layer in enumerate([*decoder.layers, decoder.norm]):
        layer.register_forward_pre_hook(partial(_swap_input, i))
    decoder.norm.register_forward_hook(partial(_swap_output, "final"))
    # ahead of FSDP2's post-forward hook (verl shards an untied lm_head as its own unit)
    module.lm_head.register_forward_hook(partial(_swap_output, "logits"), prepend=True)
    module._sampler_replay_hooks = True


def _swap(x: torch.Tensor, rows: torch.Tensor, rec: torch.Tensor) -> torch.Tensor:
    """Overwrite the recorded rows of a clone under no_grad: recorded values, identity gradient, one copy even for
    logits."""
    x = x.clone()
    with torch.no_grad():
        x[0, rows] = rec
    return x


def _swap_input(i, module, args):
    """ATW compares before swapping decoder input i (i=L is the final norm); i=0 has no preceding layer to compare."""
    if "atw" in _STATE and i:
        _atw_cosine(i, args[0], *_STATE["layers"])
    if "layers" in _STATE:
        rows, rec = _STATE["layers"]
        return (_swap(args[0], rows, rec[:, i]), *args[1:])


def _swap_output(field, module, args, out):
    if field in _STATE:
        return _swap(out, *_STATE[field])


def entropy(logits: torch.Tensor) -> torch.Tensor:
    """Logged-only entropy, without gradients; entr(0)=0 handles -inf logits beyond the tokenizer's vocabulary."""
    with torch.no_grad():
        return torch.cat([torch.special.entr(c.float().softmax(-1)).sum(-1) for c in logits.split(2048)])


# ---------------------------------------------------------------- Routing replay


def _load_routing(micro_batch, module) -> None:
    """Replay [T, L, K] expert IDs; all-zero unrecorded rows retain trainer routing, recorded IDs are distinct.
    The Qwen3-MoE router interface: model.layers[i].mlp.gate returns (logits, weights, indices), top-k > 1."""
    rec = micro_batch["routed_experts"].values().long()  # [nnz, L, K]
    ids = rec.sort(-1).values
    recorded = (ids[..., 1:] != ids[..., :-1]).all(-1).all(-1)
    assert rec.shape[-1] > 1 and not rec[~recorded].any(), "routing replay: a recorded row repeats an expert"
    rows = recorded.nonzero()[:, 0]
    _STATE["routing"] = (rows, rec[rows])
    if not hasattr(module, "_sampler_replay_routing"):
        for i, layer in enumerate(module.model.layers):
            layer.mlp.gate.register_forward_hook(partial(_route, i))
        module._sampler_replay_routing = True
        print(
            f"routing replay on: vLLM's experts at {len(rows)} of the first micro-batch's {len(rec)} positions "
            f"({len(micro_batch)} sequences)"
        )


def _route(i, module, args, out):
    """Use recorded expert IDs with trainer probabilities, preserving router gradients and top-k normalization."""
    if "routing" in _STATE:
        logits, _, idx = out
        rows, rec = _STATE["routing"]
        idx = idx.clone()
        idx[rows] = rec[:, i]
        gates = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1).gather(-1, idx)
        if module.norm_topk_prob:
            gates = gates / gates.sum(-1, keepdim=True)
        return logits, gates.to(logits.dtype), idx


# ---------------------------------------------------------------- Activation Trust Weighting (custom.atw_threshold)


def _atw_cosine(i, x, rows, rec) -> None:
    """Track each row's lowest cosine and its layer, between the trainer's input to layer i and vLLM's, before the swap.
    torch.minimum keeps a NaN for atw_weights to reject; fixed-size updates, so the hook never waits for the GPU."""
    _, lowest, layer = _STATE["atw"]
    with torch.no_grad():
        cos = F.cosine_similarity(x[0, rows].float(), rec[:, i].float(), dim=-1)
        prev = lowest[rows]
        layer[rows] = torch.where(cos < prev, i - 1, layer[rows])
        lowest[rows] = torch.minimum(prev, cos)


def atw_weights(data):
    """Pop the ATW state before backward; return padded (weight, distance, worst_layer), or None.
    distance=max(0, 1-lowest_cosine); weight=max(0, 1-distance/tau). Popping excludes checkpoint recomputation."""
    if "atw" not in _STATE:
        return None
    tau, lowest, layer = _STATE.pop("atw")
    distance = no_padding_2_padding(1 - lowest, data)
    assert torch.isfinite(distance).all(), "atw: a response token's sampling position has no recorded layers or a nan"
    distance = distance.clamp_min(0)  # cosines a rounding above 1
    return (1 - distance / tau).clamp_min(0), distance, no_padding_2_padding(layer, data)


def atw_weighted(advantages, atw, response_mask, config, metrics: dict):
    """Multiply advantages by ATW weights and report metrics; preserve the loss denominator and off-case identity."""
    if atw is None:
        return advantages
    advantages = advantages * atw[0]
    metrics.update(atw_metrics(*atw, response_mask, config.global_batch_info))
    return advantages


def atw_metrics(w, d, layer, mask, info) -> dict:
    """Of the weights w and distances d: response-token means as mini-batch shares (SUM), plus MAX; one GPU transfer,
    before rejection sampling."""
    per_token = torch.stack([d, d.clamp_min(1e-12).log10(), w, (w == 0).float(), (w > 0.99).float(), layer.float()])
    shares = (per_token * mask).sum((1, 2)) * info["dp_size"] / info["batch_num_tokens"]
    values = torch.cat([shares, torch.where(mask, d, 0).amax()[None]]).tolist()
    names = ("distance_mean", "distance_log10_mean", "weight_mean", "zeroed_frac", "full_frac", "worst_layer_mean")
    metrics = {f"atw/{name}": Metric(AggregationType.SUM, value) for name, value in zip(names, values, strict=False)}
    metrics["atw/distance_max"] = Metric(AggregationType.MAX, values[-1])
    return metrics


# ---------------------------------------------------------------- KL to the sampler (actor.sampler_kl_coef)


def sampler_kl(policy_loss, log_prob, old_log_prob, response_mask, config, metrics: dict):
    """Return policy_loss + sampler_kl_coef x verl's clipped k3 (low_var_kl: r - 1 - log r, r = p / q with p the
    trainer's and q the sampler's probability of the sampled token, log r clipped to +-20, k3 to +-10), aggregated and
    logged like actor/pg_loss: the k3 estimate of KL(q || p). old_log_prob is log q (bypass mode); kl_penalty's ratio
    is exp(ref_logprob - logprob), so the trainer's log_prob goes in as ref_logprob. With the coefficient 0, policy_loss
    itself."""
    if not config.sampler_kl_coef:
        return policy_loss
    from verl.trainer.ppo.core_algos import agg_loss, kl_penalty

    kld = kl_penalty(logprob=old_log_prob, ref_logprob=log_prob, kl_penalty="low_var_kl")
    kl = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=config.loss_agg_mode, **config.global_batch_info)
    policy_loss = policy_loss + config.sampler_kl_coef * kl
    metrics["actor/sampler_kl_loss"] = Metric(value=kl, aggregation=metrics["actor/pg_loss"].aggregation)
    return policy_loss
