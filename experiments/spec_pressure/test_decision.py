import unittest
from types import SimpleNamespace as NS
from decision import plan,visible_pages,limit_width,input_work,CAP

def req(n,out=0,computed=0):
    return NS(num_prompt_tokens=n,num_output_tokens=out,num_computed_tokens=computed)

class Tests(unittest.TestCase):
    def test_round_each_and_do_not_double_count(self):
        r={'a':req(15,1,16),'b':req(17,0,0)}
        self.assertEqual(visible_pages(r,16),3)
        for free in (0,1,3):
            p=plan('gate',r,[],16,4,free,False)
            self.assertFalse(p.bypass)
        r['a'].num_output_tokens+=1
        self.assertTrue(plan('gate',r,[],16,4,1,False).bypass)
        self.assertFalse(plan('adapt',r,[],16,4,1,False).bypass)

    def test_limit_on_actual_long_work_only(self):
        r={'a':req(32,10,42),'b':req(1323,0,1152),'c':req(40)}
        for alloc,limited,amount in (({'a':2},False,0),({'a':1,'c':20},False,20),
                                     ({'a':2,'b':172},True,171)):
            work=input_work(alloc,r)
            self.assertEqual(sum(work.values()),amount)
            for mode in ['guard','adapt','split','both','konly','block','gate']:
                p=plan(mode,r,[],16,2560,2000,True)
                self.assertEqual(p.cap,CAP if mode in ('guard','split','both','block') else 0)
                expected=mode=='guard' or (limited and mode in ('split','both','konly'))
                self.assertEqual(limit_width(mode,p,work,r),expected)

    def test_waiting_and_recovery(self):
        r={'a':req(128,4),'b':req(1024)}
        p=plan('both',r,[],16,64,50,True)
        self.assertTrue(p.bypass)
        self.assertEqual(p.cap,0)
        del r['b']
        p=plan('both',r,['a'],16,64,54,True)
        self.assertTrue(p.debt and p.bypass)
        self.assertFalse(p.pressure)
        self.assertEqual(p.cap,0)
        r={'new':req(512)}
        p=plan('both',r,['a'],16,64,50,True)
        self.assertFalse(p.bypass)
        self.assertEqual(p.cap,CAP)

    def test_no_generation(self):
        r={'a':req(512)}
        for mode in ('split','guard','konly','block','both'):
            p=plan(mode,r,[],16,512,500,False)
            self.assertEqual(p.cap,0)
            self.assertFalse(limit_width(mode,p,{'a':512},r))

    def test_capacity_errors(self):
        with self.assertRaises(ValueError):plan('bad',{},[],16,5,1,False)
        with self.assertRaises(ValueError):plan('both',{},[],16,5,5,False)
        with self.assertRaises(ValueError):visible_pages({},0)
