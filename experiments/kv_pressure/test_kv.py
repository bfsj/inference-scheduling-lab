"""CPU-only tests of projected capacity, ranking, repeated positions and hooks."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
from kv_rules import cases,allowed,snapshot,victim_order,duplicate,pages,PAGE,BLOCKS
from kv_audit import client


def active(q,consumed=0,evicted=0):
    length=len(q['token_ids'])
    return NS(request_id=q['id'],num_prompt_tokens=length,max_tokens=q['max_tokens'],
              num_computed_tokens=length+consumed,num_tokens=length+consumed,
              num_output_placeholders=0,num_preemptions=evicted,
              num_output_tokens=consumed,num_in_flight_tokens=0,priority=0)


def snap(q,consumed=0):
    return snapshot(active(q,consumed),pages(len(q['token_ids'])+consumed))


class Mechanism(unittest.TestCase):
    def test_shape(self):
        qs=cases()
        for name,batch in qs.items():
            self.assertTrue(all(len(x['token_ids'])+x['max_tokens']<1536 for x in batch))
            self.assertEqual(len(batch),len({x['id'] for x in batch}))
        self.assertLess(sum(pages(len(x['token_ids'])+x['max_tokens']) for x in qs['light']),127)
        first=[snap(q) for q in qs['growth']]
        self.assertEqual(sum(r['held'] for r in first),111)
        self.assertGreater(sum(pages(r['now']+r['remaining']) for r in first),127)

    def test_reserve_and_short_budget(self):
        qs=cases()
        q=[snap(i) for i in qs['headroom']]
        count,stop=allowed(q[:1],q[1:],127,16)
        self.assertEqual(count,3)
        self.assertEqual(stop['projected'],128)
        pair=[snap(i) for i in qs['pair']]
        self.assertEqual(allowed([],pair,127,16),(2,None))
        self.assertGreater(sum(z['held'] for z in pair)+8,127)
        self.assertEqual(allowed([],[],127,16),(0,None))
        self.assertEqual(allowed([],pair,127,1),(1,None))

    def test_fifo_and_forward_progress(self):
        q=[dict(id=i,now=x,remaining=16,held=0) for i,x in enumerate([400,1632,8])]
        self.assertEqual(allowed([],q,127,16)[0],1)
        self.assertEqual(allowed([],[dict(q[0],now=2032)],127,16)[0],1)
        with self.assertRaises(ValueError):allowed([],[dict(q[0],now=2033)],127,16)

    def test_cost_and_anti_starvation(self):
        current=[snap(q,64) for q in cases()['growth']]
        order,need=victim_order(current,127)
        self.assertEqual(need,24)
        self.assertEqual(order[0],0)
        current[0]['preemptions']=1
        self.assertEqual(victim_order(current,127)[0][0],1)
        current[1]['remaining']=3
        self.assertEqual(victim_order(current,127)[0][0],2)

    def test_accounting(self):
        self.assertEqual(duplicate(400,0,402),(400,402))
        self.assertEqual(duplicate(400,64,16),(16,400))
        self.assertEqual(duplicate(400,400,1),(0,401))
        with self.assertRaises(ValueError):duplicate(3,4,1)

    def test_sse(self):
        sample=dict(events=[[10,[1]],[112,[2]],[190,[3]]],id=1,lag=2,e2e=191,
                    usage=dict(prompt_tokens=2,completion_tokens=3))
        r=client([sample],[dict(id=1,ms=0,max_tokens=3,token_ids=[3,4])])[1]
        self.assertEqual((r['gap'],r['ttft'],r['tpot'],r['passed']),(102,12,90,0))

    def test_hook_restores_upstream(self):
        class FakeV1:
            def schedule(self,throttle):
                return self.policy,self.max_num_active_reqs,self.kv_cache_manager.watermark_blocks,[
                    x.priority for x in self.running]
        fake={name:NS() for name in ('vllm','vllm.v1','vllm.v1.core','vllm.v1.core.sched')}
        fake['vllm.v1.core.sched.async_scheduler']=NS(AsyncScheduler=FakeV1)
        fake['vllm.v1.core.sched.request_queue']=NS(SchedulingPolicy=NS(FCFS='fifo',PRIORITY='pri'))
        with patch.dict(sys.modules,fake):
            from kv_scheduler import KVPressure
        s=KVPressure.__new__(KVPressure)
        s.seq=0;s.max_num_active_reqs=16;s.label='test';s.policy='fifo'
        s.running=[active(q) for q in cases()['headroom'][:3]]
        s.waiting=[active(q) for q in cases()['headroom'][3:]]
        s.kv_cache_manager=NS(block_pool=NS(num_gpu_blocks=128,get_num_free_blocks=lambda:53),
             get_block_ids=lambda rid:([1]*pages(s.running[rid].num_computed_tokens),),watermark_blocks=0)
        s.mode='both'
        self.assertEqual(s.schedule(),('pri',3,0,[3,2,1]))
        s.mode='watermark'
        self.assertEqual(s.schedule(),('fifo',16,8,[0,0,0]))
        s.mode='observe'
        self.assertEqual(s.schedule(),('fifo',16,0,[0,0,0]))


if __name__=='__main__':unittest.main()
