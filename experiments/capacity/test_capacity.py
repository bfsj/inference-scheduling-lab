"""Small hand-calculated controls. These rows are synthetic, never scored in the report."""
import unittest
from unittest.mock import patch
from pathlib import Path
from checks import checks
from capacity import active_threshold,inspect_steps
from capacity_rules import grade,frontier,extension,bridge,MODES,RATES
from slo_bench import sequence
from slo_report import metrics

class Tests(unittest.TestCase):
    def test_plan(self):
        checks()
        plan=list(sequence(list(MODES),list(RATES),4,0))
        with patch('capacity_rules.summarize',return_value=dict(passed=64,valid_arrival=True)), \
             patch.object(Path,'read_bytes',return_value=b'{"requests":[]}'):
            self.assertFalse(bridge(Path('.'),plan)['extend'])
        with patch('capacity_rules.summarize',side_effect=[dict(passed=60 if i==7 else 64,valid_arrival=True)
                                                      for i in range(32)]), \
             patch.object(Path,'read_bytes',return_value=b'{"requests":[]}'):
            self.assertTrue(bridge(Path('.'),plan)['extend'])
            base=len(plan)
            for i,cell in enumerate(plan,1):
                if i==base:plan.extend(sequence(list(MODES),[10],4,0))
            self.assertEqual(i,128)
            self.assertEqual(len(set(c["case"] for c in plan)),128)

    def test_threshold(self):
        valid=lambda n:active_threshold(dict(running=n,waiting=0,adaptive=True,threshold=128),
                                       "adaptive",{"input_limit":2048})
        self.assertEqual([valid(i) for i in (1,2,3,4,17)],[0,1024,682,512,128])
        with self.assertRaises(ValueError):
            active_threshold(dict(running=1,waiting=1,adaptive=False,threshold=128),"adaptive",{})

    def test_confirmed(self):
        rec=[]
        step=dict(kind='step',adaptive=True,threshold=128,waiting=0,running=4,cap=2048,
                  preemptions=[],plan={})
        engine={"work_by_request":{}}
        for i in range(64):
            rid=f"cmpl-example-req-{i}-0-test"
            engine['work_by_request'][i]=dict(net=0,reported=0)
            rec.append(dict(kind='arrive',rid=rid,length=513 if i==0 else 12))
            rec.append(dict(step,seq=2*i,tokens=512 if i==0 else 12,work={rid:512 if i==0 else 12}))
            if not i:rec.append(dict(step,seq=1,tokens=1,work={rid:1}))
        measure=lambda:inspect_steps("example","adaptive",engine,rec,{"input_limit":2048},[])
        self.assertEqual(measure()['confirmed_splits'],1)
        rec[1]['tokens']=2048
        self.assertEqual(measure()['confirmed_splits'],0)
        rec[1]['work']["cmpl-example-req-0-0-test"]=513
        with self.assertRaises(ValueError):measure()

    def test_unknown(self):
        self.assertEqual(grade([60,61,62,None]),"unknown")
        self.assertEqual(grade([64,61,61,61]),"pass")
        self.assertEqual(grade([64,61,60,61]),"fail")
        self.assertEqual(frontier({8:"pass",12:"unknown",16:"fail"})['status'],"unknown")
        self.assertEqual(frontier({8:"fail",12:"pass"})['highest'],None)
        self.assertFalse(extension({"native":{"8":[61]*4,"12":[61]*4}}))

    def test_sse_boundaries(self):
        reqs=[dict(id=0,max_tokens=128,token_ids=[1]),dict(id=1,max_tokens=8,token_ids=[1])]
        rows=[]
        for q in reqs:
            n=q['max_tokens']
            rows.append(dict(id=q['id'],input_tokens=1,start=0,end=14,e2e_ms=14000,lag_ms=1,
                    usage=dict(prompt_tokens=1,completion_tokens=n),
                    events=[[250+100*j,[1]] for j in range(n)]))
        ok=metrics(rows,reqs)
        self.assertEqual((ok['passed'],ok['scheduled_pass']),(2,0))
        rows[0]['events'][-1][0]+=.01
        rows[1]['events'][0][0]+=.01
        self.assertEqual(metrics(rows,reqs)['failures'],{'first':1,'stall':1})

if __name__=='__main__':unittest.main()
