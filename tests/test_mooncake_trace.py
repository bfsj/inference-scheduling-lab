import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from checks.check_mooncake_trace import verify_window_tokens
from experiments.mooncake_trace import TraceRequest, audit_chains, iter_requests, window_records, window_rows


def req(rid, ts, length, blocks):
    return TraceRequest("conversation", rid, ts, length, 4, tuple(blocks))


class MooncakeMappingTests(unittest.TestCase):
    def test_exact_full_block_must_supply_last_logits(self):
        a = req(1,0,512,[23])
        b = req(2,1,513,[23,44])
        self.assertEqual(len(a.page_keys()), 1)
        self.assertEqual(a.page_keys(include_last_full=True), b.page_keys())
        self.assertEqual(a.tokens(), b.tokens()[:512])
        self.assertNotEqual(a.tokens()[:256], a.tokens()[256:])

    def test_different_source_blocks_and_partial_tail_never_introduce_shared_halves(self):
        a = req(1,0,800,[23,44])
        b = req(2,1,800,[23,44])
        c = req(3,2,800,[45,44])
        self.assertEqual(a.page_keys()[:2], b.page_keys()[:2])
        self.assertNotEqual(a.page_keys()[2], b.page_keys()[2])
        self.assertNotEqual(a.tokens()[:256], c.tokens()[:256])
        self.assertEqual(a.tokens(limit=630), a.tokens()[:630])
        verify_window_tokens([a,b,c])

    def test_equal_suffix_identifiers_behind_different_parents_never_hit(self):
        a = req(1,0,1025,[10,4,1])
        b = req(2,1,1025,[20,4,1])
        self.assertEqual(a.tokens()[512:1024], b.tokens()[512:1024])
        self.assertFalse(set(a.page_keys()) & set(b.page_keys()))

    def test_output_range_and_request_identity_are_disjoint(self):
        a = req(1,0,512,[4])
        b = req(2,1,512,[4])
        self.assertTrue(set(a.tokens()).isdisjoint(a.output_tokens()))
        self.assertTrue(set(a.output_tokens()).isdisjoint(b.output_tokens()))
        self.assertEqual([a.output_tokens()[0]]*2, a.output_tokens(limit=2))

    def test_hand_counted_revisits_order_and_elapsed_time(self):
        seqs = [req(1,0,512,[8]), req(2,7,513,[8,99]), req(3,7,800,[8,99]), req(4,12,512,[10])]
        raw, stats = audit_chains(seqs)
        self.assertEqual(raw, [[1,0,0,None],[2,7,2,7],[3,7,2,0],[4,12,0,None]])
        self.assertEqual(stats["known_reused_page_observations"], 4)
        selected = list(window_records(window_rows(seqs,2)))
        self.assertEqual([r["line_id"] for r in selected], [1,2,3])
        self.assertEqual([r["known_prefix_gap_ms"] for r in selected],[None,7,0])

    def test_rejected_predecessor_does_not_seed_gpu_revisit(self):
        long = req(1,0,41000,list(range(81)))
        short = req(2,2,513,[0,1])
        records = list(window_records([long,short]))
        self.assertFalse(records[0]["runnable"])
        self.assertEqual(records[1]["known_prefix_pages"],2)
        self.assertEqual(records[1]["runnable_known_prefix_pages"],0)

    def test_invalid_fields_and_out_of_order_are_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"conversation_trace.jsonl.gz"
            ok = dict(input_length=512,output_length=4,timestamp=3,hash_ids=[1])
            for bad in (dict(ok,timestamp=1),dict(ok,hash_ids=[]),dict(ok,input_length=-2)):
                with gzip.open(path,"wt") as f:
                    f.write(json.dumps(ok)+"\n"+json.dumps(bad)+"\n")
                with self.assertRaises(ValueError):
                    list(iter_requests(path))
