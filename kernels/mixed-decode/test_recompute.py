"""Offline checks. Synthetic mutations stay in memory."""
from pathlib import Path
import json
import csv
import io
import unittest
from copy import deepcopy
from recompute import compare,page_check,review,report

HERE=Path(__file__).resolve().parent


class Validation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=HERE/'results'
        cls.pairs,cls.cases=review(path)
        rows=[json.loads(line) for line in (path/'data.jsonl').read_text().splitlines()]
        cls.high=next(x for x in rows if x.get('phase')=='warm' and x['shape']=='high')
        cls.cap=rows[1]['info']['4']['kv_shape'][0]

    def test_all_rounds(self):
        self.assertEqual(len(self.pairs),24)
        self.assertEqual(len(self.cases),108)
        combined=report(self.pairs,self.cases)[-1]
        self.assertEqual((combined['n'],combined['total']),(96,6240))

    def test_history(self):
        self.assertEqual(compare([5,4,6],[5,4,6]),(0,0))
        self.assertEqual(compare([5,7,8],[5,4,6]),(2,2))

    def test_published_tables(self):
        for name, rows in (('pairs', self.pairs), ('sequences', self.cases),
                           ('summary', report(self.pairs, self.cases))):
            with self.subTest(table=name):
                buf = io.StringIO(newline='')
                writer = csv.DictWriter(buf, rows[0], lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
                self.assertEqual(buf.getvalue(), (HERE/'results'/f'{name}.csv').read_text(encoding='utf8'))

    def test_length_alias_and_missing_page(self):
        for kind in ('length','alias','missing','out_of_bounds'):
            sample=deepcopy(self.high['trace'][0])
            if kind=='length': sample['lengths'][0]+=1
            elif kind=='alias': sample['pages'][0][0]=sample['pages'][3][0]
            elif kind=='missing': sample['pages'][1].pop()
            else: sample['pages'][0][0]=self.cap
            with self.assertRaises(AssertionError):
                page_check(sample,1,self.high['actual_lens'],self.cap)

    def test_stable_prefix(self):
        first,second=deepcopy(self.high['trace'][:2])
        a=second['pages'][0]
        a[1],a[0]=a[0],a[1]
        with self.assertRaises(AssertionError):
            page_check(second,2,self.high['actual_lens'],self.cap,first)


if __name__=='__main__':
    unittest.main()
