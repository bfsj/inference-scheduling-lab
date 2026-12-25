"""K=0 drain experiment for vLLM 0.32.0 V1, one GPU, local BF16 KV, no APC.

Call guard before AsyncScheduler._update_after_schedule creates next-step
placeholders. Load this in the same service with --worker-extension-cls
skip.SkipWorker. No files in the vLLM installation are modified.

Omitting a draft forward creates a hole in draft KV. Keep K at zero until
all requests that acquired holes have finished, including paused requests
and newcomers that shared a skipped step. Restore only at a clean boundary.
This can sacrifice speculation indefinitely under continuous arrivals.
"""
import json
import os
import time
from functools import wraps


def _check_config(config):
    p = config.parallel_config
    sc = config.speculative_config
    if (config.use_v2_model_runner or sc is None or sc.method != 'draft_model'
            or sc.disable_padded_drafter_batch or config.cache_config.enable_prefix_caching
            or getattr(config.kv_transfer_config, 'kv_connector', None)
            or not config.scheduler_config.async_scheduling
            or (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size) != (1,1,1)):
        raise RuntimeError('K=0 skip requires local V1 async draft_model, TP=PP=DP=1, no APC')


def guard(scheduler, out, enabled=False):
    """Choose K for the *next* step; do not discard this step's verification."""
    if enabled and not getattr(scheduler, '_skip_checked', False):
        _check_config(scheduler.vllm_config)
        scheduler._skip_checked = True
    seq = scheduler._skip_seq = getattr(scheduler, '_skip_seq', 0) + 1
    debt = getattr(scheduler, '_skip_debt', set())
    debt.difference_update(out.finished_req_ids)
    # An abort can remove a request between two non-empty scheduling calls.
    debt.intersection_update(scheduler.requests)
    ids = out.num_scheduled_tokens.keys()
    want = int(out.num_spec_tokens_to_schedule)
    if debt and ids and not enabled:
        raise RuntimeError('drain requests before disabling K=0 skip')
    skip = bool(enabled and ids and (want == 0 or debt))
    if skip:
        debt.update(ids)
        out.num_spec_tokens_to_schedule = 0
    scheduler._skip_debt = debt
    resumed = bool(ids and not skip and want and getattr(scheduler, '_skip_paused', False))
    if skip or resumed:
        scheduler._skip_paused = skip
    # TP=1 in-process V1 executor passes this dataclass to the GPU runner.
    # The worker checks the marker; losing it must not look like a successful skip.
    out._skip_marker = (seq, skip)
    return dict(skip_requested=skip, skip_seq=seq, skip_want=want, skip_debt=len(debt),
                skip_forced=bool(skip and want), skip_resumed=resumed)


def _proposal(runner, out, sampled, original, empty):
    """Keep the same async target-state updates that precede drafter.propose."""
    marker = getattr(out, '_skip_marker', None)
    if marker is None:
        raise RuntimeError('missing K=0 scheduling marker on worker')
    seq, skip = marker
    k = int(out.num_spec_tokens_to_schedule)
    ids = list(runner.input_batch.req_ids)
    if set(ids) != set(out.num_scheduled_tokens):
        raise RuntimeError('batch identity mismatch')
    # Independent worker-side invariant. Retain identities, not reused slots.
    dirty = getattr(runner, '_skip_dirty', {})
    dirty = {rid: state for rid, state in dirty.items()
             if runner.requests.get(rid) is state}
    if skip:
        if k:
            raise RuntimeError('cannot omit forward with nonzero scheduled K')
        if not getattr(runner, '_skip_checked', False):
            _check_config(runner.vllm_config)
            runner._skip_checked = True
        next_ids, counts = runner.drafter.prepare_next_token_ids_padded(
            sampled, runner.requests, runner.input_batch, runner.discard_request_mask.gpu)
        runner._copy_valid_sampled_token_count(next_ids, counts)
        runner._draft_probs = runner._draft_prob_req_ids = None
        runner.drafter._last_draft_probs = None
        runner.drafter.num_speculative_tokens = 0
        result = empty(len(ids), next_ids)
        dirty.update((rid, runner.requests[rid]) for rid in ids)
    else:
        if any(rid in dirty for rid in ids):
            raise RuntimeError('cannot read KV of a request with missing draft steps')
        result = original()
    runner._skip_dirty = dirty
    return result, dict(seq=seq, t=time.time(), batch=len(ids), k=k, skip=skip, ids=ids,
                        draft_width=int(result.shape[1]), worker_debt=len(dirty))


def install():
    """Patch the experiment process only. Shared trace work across all arms."""
    import torch
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    prev = GPUModelRunner.propose_draft_token_ids
    if getattr(prev, '_skip_patch', False):
        return

    def empty(n, next_ids):
        return next_ids.new_empty((n, 0), dtype=torch.int64)

    @wraps(prev)
    def wrapped(self, scheduler_output, sampled_token_ids, *args, **kwargs):
        def call():
            return prev(self, scheduler_output, sampled_token_ids, *args, **kwargs)
        result, record = _proposal(self, scheduler_output, sampled_token_ids, call, empty)
        if not hasattr(self, '_skip_trace'):
            self._skip_trace = open(os.environ['SPEC_SKIP_TRACE'], 'a', buffering=1)
        print(json.dumps(record, separators=(',', ':')), file=self._skip_trace)
        return result
    wrapped._skip_patch = True
    GPUModelRunner.propose_draft_token_ids = wrapped


class _WorkerExtension:
    pass


def __getattr__(name):
    # resolve_obj_by_qualname() calls getattr during worker initialization.
    # Importing the scheduler or CPU tests need not import torch or CUDA.
    if name == 'SkipWorker':
        install()
        return _WorkerExtension
    raise AttributeError(name)
