"""Run locally with python -B -m unittest discover -s experiments/quantization/kvcache."""
import math
import unittest

import analyze as a


class Checks(unittest.TestCase):
    def test_tail_starts_at_second_token_of_original_window(self):
        # Prefix losses must be excluded. There are 3,840 earlier predictions.
        rows=[dict(kind='long',prompt=i,i=i,nll=[30.]*3840+[1.]*255,steps=4)
              for i in range(32)]
        self.assertAlmostEqual(a.ppl(a.quality(rows,'long',list(range(32)))),math.e)
        rows[-1]['prompt']=0
        with self.assertRaises(AssertionError):
            a.quality(rows,'long',list(range(32)))

    def test_teacher_must_be_complete(self):
        rows=[dict(kind='teacher',prompt=i,i=i,nll=[1.]*255,tokens_checked=255)
              for i in range(32)]
        rows[-1]['tokens_checked']=254
        with self.assertRaises(AssertionError):
            a.quality(rows,'teacher',list(range(32)))

    def test_speed_is_ratio_of_totals(self):
        self.assertEqual(a.speed([dict(tokens=100,ns=10**9),dict(tokens=100,ns=3*10**9)]),50)
        self.assertEqual(a.paired_range([1.]*32,[1.]*32),(0.,0.))

    def test_alignment_and_timing(self):
        g=dict(arm='bf16-int8',b=1,n=512,r=1,ns=129_000_000,engine_steps=128,
               inp=a.fingerprint(a.inputs(1,512,1)),peak_alloc=1024,ids=[[0]*128],
               events_ns=[[1_000_000*i for i in range(1,129)]])
        row=a.metrics(g)
        self.assertEqual(row['mean_tpot_ms'],1.)
        self.assertEqual(row['mean_ttft_ms'],1.)
        g['events_ns'][0][-1]=0
        with self.assertRaises(AssertionError):
            a.metrics(g)

    def test_same_number_of_slots(self):
        self.assertEqual(a.KV_TOKENS,73728)
        for name,expected in [('bf16',144.),('int8',74.25),('fp8',74.25),('int4',38.25)]:
            self.assertEqual(a.SIDE[name]*36*8*2/1024,expected)
            self.assertTrue(all(b*(n+128)<=a.KV_TOKENS for b,n in a.SHAPES))


if __name__=='__main__':
    unittest.main()
