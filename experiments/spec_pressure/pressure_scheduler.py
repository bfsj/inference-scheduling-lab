"""Experimental V1 scheduler; never import it into an unconfigured service."""
import json
import time
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from sd_scheduler import MeasuredScheduler
from policy import choose
from skip import guard
from decision import GATED,CAP,plan,input_work,limit_width

class PressureScheduler(MeasuredScheduler):
    # Share v1 control-file, per-request acceptance and label/drain semantics.
    def schedule(self, throttle_prefills=False):
        cfg=self.scheduler_config
        old=cfg.long_prefill_token_threshold
        adaptive=self.adaptive_long_prefill_threshold
        generating=any(r.num_output_tokens>0 for r in self.running)
        long=any(r.num_prompt_tokens-r.num_computed_tokens>CAP for r in self.running)
        if self.waiting:
            long=long or self.waiting.peek_request().num_prompt_tokens>CAP
        pool=self.kv_cache_manager.block_pool
        self.pending=len(self.waiting)
        self.block=int(self.cache_config.block_size)
        dirty=getattr(self,'_skip_debt',set()).difference(getattr(self,'finished_req_ids',()))
        self.plan=plan(self.mode,self.requests,dirty,
                       self.block,pool.num_gpu_blocks,pool.get_num_free_blocks(),bool(generating and long))
        self.cap=self.plan.cap
        if self.cap:
            cfg.long_prefill_token_threshold=self.cap
            self.adaptive_long_prefill_threshold=False
        try:
            # Use upstream allocation exactly once. Do not call the old cap override.
            return AsyncScheduler.schedule(self,throttle_prefills)
        finally:
            cfg.long_prefill_token_threshold=old
            self.adaptive_long_prefill_threshold=adaptive

    def _update_after_schedule(self,out):
        tic=time.perf_counter()
        ids=list(out.num_scheduled_tokens)
        p=self.plan
        raw=int(out.num_spec_tokens_to_schedule)
        work=input_work(out.num_scheduled_tokens,self.requests)
        limited=limit_width(self.mode,p,work,self.requests)
        rates={}
        reason='upstream'
        if ids and self.mode!='table':
            if self.mode in GATED and p.pressure:
                k,reason=0,'capacity'
            else:
                k,reason,rates=choose([self.hist[i] for i in ids],self.last,limited)
            out.num_spec_tokens_to_schedule=k
        meta=guard(self,out,enabled=self.mode in GATED)
        if ids and self.mode!='table':
            if bool(meta['skip_requested'])!=p.bypass:
                raise RuntimeError('capacity gate and worker debt disagree')
            if meta['skip_forced']:reason='drain'
            self.last=int(out.num_spec_tokens_to_schedule)
        overhead=(time.perf_counter()-tic)*1e6
        if ids:
            row=dict(label=self.label,mode=self.mode,b=len(ids),ids=ids,pre=sum(work.values()),
                     pre_i=list(work.values()),long_i=[int(self.requests[i].num_prompt_tokens>CAP) for i in ids],
                     cap=p.cap,raw=raw,reason=reason,rates=rates,t=time.time(),limited=limited,
                     control_us=overhead,next_k=int(out.num_spec_tokens_to_schedule),
                     verify=[len(out.scheduled_spec_decode_tokens.get(i,())) for i in ids],
                     waiting=self.pending,block=self.block,**vars_without_cap(p),
                     preempted=sorted(out.preempted_req_ids or ()),
                     resumed=sorted(out.scheduled_cached_reqs.resumed_req_ids or ()),**meta)
        AsyncScheduler._update_after_schedule(self,out)
        if ids:
            print(json.dumps(row,separators=(',',':')),file=self.log)

def vars_without_cap(p):
    return {k:v for k,v in vars(p).items() if k!='cap'}
