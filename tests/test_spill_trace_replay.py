import unittest

from experiments.spill_trace_replay import Lane


class SerialLedgerTests(unittest.TestCase):
    def test_cold_miss_lost_first_revisit_then_restore(self):
        # Exactly two physical slots hold one prompt page and one suffix token.
        # A, B, A, B, A: the first eviction of A precedes any repeat observation.
        expected = {"off": (0, 0, 0, 0, 0), "all": (2, 3, 2, 0, 0),
                    # B has now been seen twice too; its store at the final A is unread.
                    "selective": (2, 1, 1, 0, 1)}
        for arm in expected:
            with self.subTest(arm=arm):
                lane = Lane(2, 2, arm, 32)
                restored = []
                for rid, key in enumerate("ABABA", 1):
                    total, gpu = lane.run(rid,257,1,(key,))
                    restored.append(total-gpu)
                c = lane.finish()
                self.assertEqual((c["stores"],c["restores"],c["read_stores"],
                                  c["unread_at_eviction"],c["unread_at_end"]), expected[arm])
                self.assertEqual(restored[2], int(arm == "all"))
                self.assertEqual(restored[4], int(arm != "off"))

    def test_unused_spills_split_and_last_page_recomputed(self):
        lane = Lane(2, 1, "all", 32)
        for rid,key in enumerate("ABCD"):
            lane.run(rid,257,1,(key,))
        counts = lane.finish()
        self.assertEqual((counts["stores"],counts["unread_at_eviction"],counts["unread_at_end"]),
                         (3,2,1))
        lane = Lane(2, 2, "all", 32)
        self.assertEqual(lane.run(1,256,1,("A",)),(0,0))
        self.assertEqual(lane.run(2,256,1,("A",)),(0,0))
        self.assertEqual(lane.run(3,257,1,("A",)),(1,1))
