"""vLLM 0.32 V1 plug-in for this text-only, greedy, non-speculative workload.

The engine still owns request admission, prefix lookup, page lifetime and
sampling. No change to the installed vLLM package. Select an arm via a local
file between drained trials, never from the contents of a client prompt.
"""
import json
import os
from pathlib import Path
from time import perf_counter, thread_time, time
from threading import get_ident

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from budget import Budget, DYNAMIC


class Instrument:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.scheduler_config
        if (self.vllm_config.speculative_config is not None or
                not cfg.enable_chunked_prefill or self.parallel_config.pipeline_parallel_size != 1
                or bool(cfg.async_scheduling) != isinstance(self, AsyncScheduler)
                or cfg.policy != "fcfs"):
            raise ValueError("only greedy FCFS chunked text runs with matching sync/async scheduler")
        self._control = Path(os.environ["SLO_CONTROL"])
        self._steps = self._control.with_name("steps.jsonl").open("x",buffering=1)
        self._seq = 0
        self._active = {}
        self._arrivals = {}
        self._last = {}
        self._tag = None
        self._mode = "native"
        self._budget = None
        self._record("init",limit=self.max_num_scheduled_tokens,
                     input_limit=cfg.max_num_batched_tokens, seqs=cfg.max_num_seqs,
                     adaptive=self.adaptive_long_prefill_threshold,
                     threshold=cfg.long_prefill_token_threshold,
                     asynchronous=cfg.async_scheduling,
                     tp=self.parallel_config.tensor_parallel_size)

    def _record(self, kind, **data):
        print(json.dumps(dict(kind=kind, case=self._tag, t=time(), **data),
                         separators=(",",":")), file=self._steps)

    def add_request(self, request):
        if not self.requests:
            cfg = json.loads(self._control.read_bytes())
            if self._tag != cfg["case"]:
                if self._active or self._arrivals or self._last:
                    raise RuntimeError("must drain a trial before switching")
                mode = cfg["mode"]
                if mode not in ("native","fixed128","fixed1024","adaptive",*DYNAMIC):
                    raise ValueError(mode)
                self._budget = Budget(cfg["profile"],mode) if mode in DYNAMIC else None
                self._mode, self._tag = mode, cfg["case"]
                self._record("arm",mode=mode)
        self._arrivals[request.request_id] = perf_counter()
        super().add_request(request)
        self._record("arrive",rid=request.request_id,length=request.num_prompt_tokens,
                     salt=request.cache_salt)

    def _free_request(self, request, *args, **kwargs):
        self._arrivals.pop(request.request_id,None)
        self._last.pop(request.request_id,None)
        return super()._free_request(request,*args,**kwargs)

    def _front_prefill(self):
        """Snapshot only. Admission, cache references and completion stay in V1."""
        for r in self.running:
            if r.is_prefill_chunk:
                # Includes work already scheduled in the asynchronous pipeline.
                n = r.num_tokens_with_spec + r.num_output_placeholders - r.num_computed_tokens
                return (r.request_id, n) if n > 0 else (None, None)
        if len(self.running) + self.num_waiting_for_streaming_input >= self.max_num_active_reqs:
            return None, None
        queue = self.kv_holding_waiting or self.waiting
        if not queue or self.connector is not None or self.prefix_replay_tokens:
            return None, None
        r = queue.peek_request()
        hit = r.num_computed_tokens
        if not hit:
            # Local dense KV only. Do not duplicate external cache events.
            if self.kv_cache_manager.enable_kv_cache_events:
                return None, None
            _, hit, _ = self.kv_cache_manager.get_computed_blocks(r)
        n = r.num_tokens - hit
        return (r.request_id, n) if n > 0 else (None, None)

    def _decision(self, now, ceiling, throttle_prefills=False):
        # A placeholder can mean that the first sampled token is still in flight.
        streams = [r for r in self.running if not r.is_prefill_chunk]
        decodes = len(streams)
        gap = max(((now-self._last.get(r.request_id,now))*1000 for r in streams),default=0.)
        oldest = min((self._arrivals[r.request_id] for r in self.running if r.is_prefill_chunk),
                     default=now)
        has_wait = len(self.running) > decodes or bool(self.waiting)
        if self.waiting:
            oldest = min(oldest, self._arrivals[self.waiting.peek_request().request_id])
        age = (now-oldest)*1000 if has_wait else None
        pending = sum(max(0.,step["predicted_ms"]-(now-step["tic"])*1000)
                      for step in self._active.values())
        # In V1 AsyncScheduler only a non-partial input or a decode can
        # have an output placeholder. Check the exact in-flight batch too.
        covered = False
        if self._budget.balanced and streams and len(self._active)==1:
            in_flight = next(iter(self._active.values()))["work"]
            covered = all(r.num_output_placeholders > 0 and r.request_id in in_flight
                          for r in streams)
        extra = {}
        if self._budget.stepaware:
            head, remaining = None, None
            if decodes and has_wait and not throttle_prefills:
                head, remaining = self._front_prefill()
            extra = dict(head_id=head, remaining=remaining)
        choice = self._budget.choose(ceiling,decodes,gap,age,pending,covered,
                                     remaining=extra.get("remaining"))
        # A previously chunked prefill may be ahead of a newer decode. Protect
        # the latter within a tight cap. Stable order within each class.
        if self._mode!="shadow" and 0 < decodes < len(self.running):
            self.running.sort(key=lambda r:r.is_prefill_chunk)
        return dict(vars(choice),gap_ms=gap,age_ms=age,pending_ms=pending,decodes=decodes,
                    covered=covered, **extra)

    def schedule(self, throttle_prefills=False):
        tic = perf_counter()
        start = time()
        cfg = self.scheduler_config
        limit = self.max_num_scheduled_tokens
        threshold, adaptive = cfg.long_prefill_token_threshold, self.adaptive_long_prefill_threshold
        running, waiting = self.get_request_counts()
        plan = {}
        try:
            if self._budget is not None:
                plan = self._decision(tic,limit,throttle_prefills)
                if self._mode!="shadow":
                    self.max_num_scheduled_tokens = plan["cap"]
            elif self._mode.startswith("fixed"):
                self.max_num_scheduled_tokens = min(limit,int(self._mode[5:]))
            elif self._mode == "adaptive":
                cfg.long_prefill_token_threshold = 128
                self.adaptive_long_prefill_threshold = True
            cap = self.max_num_scheduled_tokens
            # Capture flags as seen *inside* the call, before finally restores
            # the defaults. Observe only. Actual clipping is audited from work.
            installed_adaptive=self.adaptive_long_prefill_threshold
            installed_threshold=cfg.long_prefill_token_threshold
            before = perf_counter()
            out = super().schedule(throttle_prefills)
            after = perf_counter()
        finally:
            self.max_num_scheduled_tokens = limit
            if self._mode == "adaptive":
                cfg.long_prefill_token_threshold = threshold
                self.adaptive_long_prefill_threshold = adaptive
        if out.total_num_scheduled_tokens:
            self._seq += 1
            n = out.total_num_scheduled_tokens
            if not 0 < n <= cap:
                raise AssertionError((n,cap))
            expected, extra = self._budget.estimate(n) if self._budget else (0.,0.)
            self._active[id(out)] = dict(seq=self._seq, tic=tic, start=start,
                adaptive=installed_adaptive, threshold=installed_threshold,
                tokens=n, work=dict(out.num_scheduled_tokens), cap=cap, running=running,
                preemptions=sorted(out.preempted_req_ids or ()),
                waiting=waiting, predicted_ms=expected, extra_ms=extra, plan=plan,
                pending=len(self._active), control_us=(before-tic)*1e6,
                stock_us=(after-before)*1e6, schedule_us=(perf_counter()-tic)*1e6)
        return out

    def update_from_output(self, scheduler_output, model_runner_output, *args, **kwargs):
        outputs = super().update_from_output(scheduler_output,model_runner_output,*args,**kwargs)
        now = perf_counter()
        step = self._active.pop(id(scheduler_output),None)
        if step is not None:
            emitted = []
            cached = {}
            for batch in outputs.values():
                for item in batch.outputs:
                    if item.prefill_stats is not None:
                        cached[item.request_id] = int(item.prefill_stats.num_cached_tokens)
                    if item.new_token_ids:
                        emitted.append(item.request_id)
                        if item.request_id in self._arrivals:
                            self._last[item.request_id] = now
            # Successive callback deltas avoid summing overlapping async
            # schedule-to-update intervals. thread_time excludes blocked time.
            self._record("step",**step,emitted=emitted,cached=cached,total_ms=(now-step["tic"])*1000,
                         callback_mono=now,callback_thread=get_ident(),callback_cpu=thread_time())
        return outputs


class AsyncBudgetScheduler(Instrument, AsyncScheduler):
    pass


class SyncBudgetScheduler(Instrument, Scheduler):
    pass
