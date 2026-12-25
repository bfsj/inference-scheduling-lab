"""Experimental local V1 scheduler, activated only via --scheduler-cls."""
import json,os
from pathlib import Path
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from policy import History


class MeasuredScheduler(AsyncScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.ctrl=Path(os.environ['SPEC_CONTROL'])
        self.log=self.ctrl.with_name('steps.jsonl').open('x',buffering=1)
        self.mode='table'
        self.label='initial'
        self.hist={}
        self.last=1
        self.paused=False
        self.cap=0

    def add_request(self,request):
        tag=json.loads(self.ctrl.read_bytes())
        if tag['label']!=self.label:
            if self.requests:raise RuntimeError('policy can change only after drain')
            self.mode=tag['mode']
            self.label=tag['label']
            self.last=1
            self.paused=False
            self.hist.clear()
        self.hist[request.request_id]=History()
        return super().add_request(request)

    def make_spec_decoding_stats(self,spec_decoding_stats,num_draft_tokens,num_accepted_tokens,
                                  num_invalid_spec_tokens,request_id):
        h=self.hist.get(request_id)
        if h is not None:h.add(num_draft_tokens,num_accepted_tokens)
        return super().make_spec_decoding_stats(spec_decoding_stats,num_draft_tokens,
                num_accepted_tokens,num_invalid_spec_tokens,request_id)
