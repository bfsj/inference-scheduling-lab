import unittest
from policy import History,choose


class Policy(unittest.TestCase):
    def test_cold_and_pressure(self):
        self.assertEqual(choose([History()])[:2],(2,'probe'))
        self.assertEqual(choose([History()],2,True)[:2],(1,'prefill'))
    def test_history(self):
        h=History()
        for t in range(16):h.add(4,4)
        self.assertEqual(choose([h])[0],4)
        for t in range(16):h.add(2,0)
        self.assertEqual(len(h.rows),16)
        self.assertEqual(choose([h])[0],1)
        h.add(0,0)
        with self.assertRaises(ValueError):h.add(1,2)
    def test_no_count_unreached(self):
        a,b=History(),History()
        a.add(1,0);b.add(4,0)
        self.assertEqual(a.gains(),b.gains())
