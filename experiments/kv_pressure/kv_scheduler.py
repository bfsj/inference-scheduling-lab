"""Policy changes are confined to a single V1 schedule() invocation."""
import json
import os
from pathlib import Path
import time
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from kv_rules import ARMS,PAGE,BLOCKS,allowed,snapshot,victim_order,duplicate,pages


class KVPressure(AsyncScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        cfg=self.vllm_config
        pool=self.kv_cache_manager.block_pool
        if (cfg.use_v2_model_runner or not self.scheduler_config.async_scheduling or
                cfg.speculative_config or cfg.kv_transfer_config or cfg.cache_config.enable_prefix_caching
                or self.policy!=SchedulingPolicy.FCFS or not self.scheduler_reserve_full_isl
                or pool.num_gpu_blocks!=BLOCKS or self.cache_config.block_size!=PAGE
                or self.kv_cache_manager.watermark_blocks!=0):
            raise RuntimeError('unexpected vLLM version or admission configuration')
        self.ctrl=Path(os.environ['KV_CONTROL'])
        self.log=self.ctrl.with_name('steps.jsonl').open('x',buffering=1)
        self.mode='observe'
        self.label='init'
        self.high={}
        self.seq=0

    def add_request(self,request):
        tag=json.loads(self.ctrl.read_bytes())
        if tag['label']!=self.label:
            if self.requests:
                raise RuntimeError('switch modes only on a drained engine')
            self.label=tag['label']
            self.mode=tag['arm']
            if self.mode not in ARMS:
                raise ValueError(self.mode)
            self.high={}
        return super().add_request(request)

    def schedule(self,throttle_prefills=False):
        tic=time.perf_counter()
        self.seq+=1
        mgr=self.kv_cache_manager
        pool=mgr.block_pool
        capacity=pool.num_gpu_blocks-1
        free=pool.get_num_free_blocks()
        active=list(self.running)
        positions=[x.priority for x in active]
        old_limit=self.max_num_active_reqs
        old_policy=self.policy
        old_water=mgr.watermark_blocks
        held=[]
        for r in active:
            blocks=mgr.get_block_ids(r.request_id)
            if len(blocks)!=1:
                raise RuntimeError('single-group full attention only')
            held.append(snapshot(r,len(blocks[0])))
        queue=[snapshot(r,0) for r in self.waiting]
        max_active,stop=allowed(held,queue,capacity,old_limit)
        order,shortfall=victim_order(held,capacity)
        reserve=self.mode in ('admit','both')
        cost=self.mode in ('cost','both')
        try:
            if reserve and stop:
                self.max_num_active_reqs=max_active
            if self.mode=='watermark':
                # Same field used by --watermark 0.0625 for a 128-block pool.
                mgr.watermark_blocks=8
            if cost and active:
                # Only the two preemption branches in pinned v0.32 consult
                # this field. The FCFS queues are never replaced or resorted.
                self.policy=SchedulingPolicy.PRIORITY
                scores={i:len(order)-rank for rank,i in enumerate(order)}
                for r in active:
                    r.priority=scores[r.request_id]
            self.frame=dict(label=self.label,arm=self.mode,seq=self.seq,t=time.time(),
                active=held,waiting=queue,capacity=capacity,free=free,
                watermark=mgr.watermark_blocks,cap=self.max_num_active_reqs,
                blocked=stop if reserve else None,proposed_order=order,shortfall=shortfall,
                cost_enabled=cost,preemptions=[],plan_us=(time.perf_counter()-tic)*1e6)
            return super().schedule(throttle_prefills)
        finally:
            for r,k in zip(active,positions):
                r.priority=k
            self.policy=old_policy
            self.max_num_active_reqs=old_limit
            mgr.watermark_blocks=old_water

    def _preempt_request(self,request,timestamp,drop_stale_output=False):
        pool=self.kv_cache_manager.block_pool
        before=pool.get_num_free_blocks()
        event=dict(id=request.request_id,seen=request.num_computed_tokens,output=request.num_output_tokens,
                   in_flight=request.num_in_flight_tokens,priority=request.priority)
        super()._preempt_request(request,timestamp,drop_stale_output)
        event['freed']=pool.get_num_free_blocks()-before
        self.frame['preemptions'].append(event)

    def _update_after_schedule(self,out):
        f=self.frame
        f['scheduled']={}
        for i,n in out.num_scheduled_tokens.items():
            req=self.requests[i]
            start=req.num_computed_tokens
            repeat,self.high[i]=duplicate(self.high.get(i,0),start,n)
            f['scheduled'][i]=dict(start=start,count=n,recomputed=repeat,
                                   output=req.num_output_tokens,prompt=req.num_prompt_tokens)
        f['resumed']=sorted(out.scheduled_cached_reqs.resumed_req_ids)
        f['preempted']=sorted(out.preempted_req_ids or ())
        f['free_after']=self.kv_cache_manager.block_pool.get_num_free_blocks()
        # Count cases where an otherwise fitting FIFO head is kept out.
        # No surplus credit for a head that was too large to begin with.
        f['denied']=None
        if (self.waiting and self.running and not f['preempted'] and
                out.total_num_scheduled_tokens<self.max_num_scheduled_tokens):
            head=self.waiting.peek_request()
            required=pages(head.num_tokens)
            if required<=f['free_after'] and not head.num_stale_output_tokens:
                if f['blocked'] and head.request_id==f['blocked']['id'] and len(self.running)>=f['cap']:
                    f['denied']=head.request_id
                if f['watermark'] and required+f['watermark']>f['free_after']:
                    f['denied']=head.request_id
        super()._update_after_schedule(out)
        if f['scheduled'] or f['preemptions'] or f['waiting']:
            print(json.dumps(f,separators=(',',':')),file=self.log)
