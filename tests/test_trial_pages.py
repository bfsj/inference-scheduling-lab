import importlib.util
import unittest
from collections import OrderedDict

from engine.spill_policy import RecentPrefixes
from engine.trial_pages import TrialPages


class AdmissionTests(unittest.TestCase):
    def test_four_successes_per_rolling_32_and_bounded_trial_occupancy(self):
        tier = TrialPages(32)
        history = RecentPrefixes(32)
        cpu = OrderedDict()
        for key in range(4):
            history.observe(key, [key])
            tier.advance()
            why, victim, chain = tier.plan(key, history, cpu, 32, set())
            self.assertEqual((why,victim,chain), ("eligible",None,()))
            tier.stored(key, chain)
            cpu[key] = True
        for rid in range(5, 33):
            history.observe(rid,[rid])
            tier.advance()
            self.assertEqual(tier.plan(rid, history, cpu, 32, set())[0], "trial_budget")
        history.observe(33, [33])
        tier.advance()
        self.assertEqual(tier.plan(33, history, cpu, 32, set()), ("eligible",0,()))
        self.assertEqual(tier.peak, 4)

    def test_ancestor_chain_and_protected_match_cannot_be_evicted(self):
        tier = TrialPages(4)
        history = RecentPrefixes()
        history.observe(1,[10,20,30])
        cpu = OrderedDict([(10,True),(20,True)])
        self.assertEqual(tier.plan(30,history,{20:True},4,set())[0],"trial_ancestor")
        self.assertEqual(tier.plan(30,history,cpu,4,set()),("eligible",None,(20,10)))
        tier.stored(30,(20,10))
        cpu.update({30:True,40:True})
        history.observe(2,[50])
        self.assertEqual(tier.plan(50,history,cpu,4,{30})[0],"trial_capacity")
        self.assertEqual(tier.plan(50,history,cpu,4,set()),("eligible",30,()))
        history.observe(3,[50])  # Now mature and allowed to compete via ordinary LRU.
        self.assertEqual(tier.plan(50,history,cpu,4,{30}),("eligible",40,None))
        del tier.ancestors[30]
        history.observe(4,[60])
        self.assertEqual(tier.plan(60,history,cpu,4,set())[0],"trial_capacity")


@unittest.skipUnless(importlib.util.find_spec("nanovllm") and importlib.util.find_spec("torch"),
                     "pinned nano-vLLM and torch required")
class WorkerTests(unittest.TestCase):
    def setUp(self):
        import torch
        from engine.cpu_prefix_cache import TieredBlocks
        from engine.worker_pages import WorkerPageStore
        self.tensor = torch.zeros(2, 3, 2, 256, 2, 4, dtype=torch.bfloat16)
        self.worker = WorkerPageStore(self.tensor)
        self.manager = TieredBlocks(2,256,(),4,self.worker.handle,spill_policy="trial",spill_audit=True)

    def request(self,rid,value):
        from nanovllm.engine.sequence import Sequence
        seq = Sequence([value]*256+[1])
        seq.rid = rid
        return seq

    def acquire(self,seq):
        hits = self.manager.can_allocate(seq)
        self.manager.allocate(seq,hits)
        return seq

    def finish(self,seq):
        for i,gid in enumerate(seq.block_table):
            if i >= seq.num_cached_tokens // 256:
                for layer in range(3):
                    self.tensor[:,layer,gid].fill_(seq.block(i)[0]+layer)
        seq.num_scheduled_tokens = len(seq)-seq.num_cached_tokens
        self.manager.hash_blocks(seq)
        self.manager.deallocate(seq)

    def test_restore_promotes_in_place_with_real_layer_content_then_cancel(self):
        import torch
        a = self.acquire(self.request(1,11))
        key, = self.manager.prompt_keys(a)
        self.finish(a)
        self.finish(self.acquire(self.request(2,22)))
        location = self.manager.cpu[key].slot,self.manager.cpu[key].generation
        seq = self.acquire(self.request(3,11))
        self.assertEqual(seq.last_admission_cpu_pages,1)
        for l in range(3):
            page = self.tensor[:,l,seq.block_table[0]]
            self.assertTrue(torch.equal(page,torch.full_like(page,11+l)))
        entry = self.manager.cpu[key]
        self.assertEqual((entry.slot,entry.generation),location)
        self.assertNotIn(key,self.manager.trial.ancestors)
        marks = [e for e in self.manager.transfer_events if e["page_hash"] == key]
        self.assertEqual([e["direction"] for e in marks],["D2H","H2D"])
        self.manager.deallocate(seq)  # Disconnect before suffix execution.
        self.assertFalse(self.manager.used_block_ids)
        self.assertEqual(len(self.manager.free_block_ids),2)
        self.assertEqual(self.manager.cache_stats()["trial_promotions"],1)
        for _ in range(3):
            self.manager.can_allocate(seq)
        self.manager.deallocate(self.acquire(seq))  # same logical request after preemption
        self.assertEqual(self.manager.trial.admissions,3)
        observed = [e for e in self.manager.policy_events if e["action"]=="admit"]
        self.assertEqual([e["new_logical_admission"] for e in observed], [True,True,True,False])
        self.assertEqual([e["admitted_count"] for e in observed], [1,2,3,3])

    def test_generation_ledger_rolling_rate_and_unread_eviction(self):
        for rid in range(1,100):
            self.finish(self.acquire(self.request(rid,100+rid)))
        bm = self.manager
        stats = bm.cache_stats()
        stores = [e for e in bm.policy_events if e["action"]=="trial_store"]
        evictions = [e for e in bm.policy_events if e["action"]=="trial_evict"]
        self.assertEqual(len(stores),stats["trial_stores"])
        self.assertGreater(len(evictions),0)
        identities = [(e["slot"],e["generation"],e["page_hash"]) for e in stores]
        self.assertEqual(len(set(identities)),len(stores))
        self.assertTrue(all((e["slot"],e["generation"],e["page_hash"]) in identities for e in evictions))
        for e in stores:
            self.assertLessEqual(sum(e["admitted_count"]-32 < x["admitted_count"] <= e["admitted_count"]
                                     for x in stores),4)
        self.assertEqual(stats["trial_stores"],stats["trial_unused_evicted"]+stats["trial_unused_at_end"])
        self.assertEqual(stats["trial_d2h_bytes"],stats["d2h_bytes"])
        self.assertLessEqual(stats["trial_peak_resident"],4)
        self.assertGreater(stats["trial_budget_skips"],0)

    def test_failed_restore_abandons_epoch_without_promotion_or_gpu_leak(self):
        self.finish(self.acquire(self.request(1,11)))
        self.finish(self.acquire(self.request(2,22)))
        def lose_ack(cmd):
            result = self.worker.handle(cmd)
            if cmd[1]=="restore":
                raise TimeoutError("restore reply lost")
            return result
        self.manager.exchange = lose_ack
        with self.assertRaisesRegex(TimeoutError,"reply lost"):
            self.acquire(self.request(3,11))
        self.assertFalse(self.manager.valid)
        self.assertFalse(self.manager.used_block_ids)
        self.assertFalse(self.manager.trial.ancestors)
        self.assertEqual(self.manager.trial.promotions,0)
