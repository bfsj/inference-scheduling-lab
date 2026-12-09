import importlib.util
import unittest

from engine.spill_policy import RecentPrefixes


class WindowTests(unittest.TestCase):
    def test_unique_ids_include_cold_requests_and_expire_without_refresh_on_probe(self):
        history = RecentPrefixes(3)
        history.observe(1, [11, 21])
        self.assertFalse(history.observe(1, [11, 21]))
        for _ in range(3):
            self.assertEqual(history.admit(21, lambda _: True), (False, "not_repeated"))
        history.observe(2, [11, 21])
        self.assertEqual(history.admit(21, {11}.__contains__), (True, "eligible"))
        history.observe(3, [])
        history.observe(4, [])
        self.assertEqual(list(history.requests), [2, 3, 4])
        self.assertEqual(history.admit(21, set().__contains__), (False, "not_repeated"))
        history.observe(5, [])
        self.assertFalse(history.parents)
        self.assertFalse(history.counts)

    def test_full_ancestry_is_required_and_chain_identity_distinguishes_equal_suffix(self):
        history = RecentPrefixes()
        history.observe(11, [100, 200, 300])
        history.observe(12, [100, 200, 300])
        history.observe(13, [400, 500])  # same suffix content under another chain key
        self.assertEqual(history.admit(300, {200}.__contains__), (False, "ancestor_missing"))
        self.assertEqual(history.admit(300, {100, 200}.__contains__), (True, "eligible"))
        self.assertEqual(history.admit(500, {400}.__contains__), (False, "not_repeated"))
        self.assertGreater(history.memory_bytes(), 0)


@unittest.skipUnless(importlib.util.find_spec("nanovllm") and importlib.util.find_spec("torch"),
                     "pinned nano-vLLM and torch required")
class TierTests(unittest.TestCase):
    def setUp(self):
        import torch
        from engine.cpu_prefix_cache import TieredBlocks
        from engine.worker_pages import WorkerPageStore
        self.kv = torch.zeros(2, 2, 2, 256, 2, 2, dtype=torch.bfloat16)
        self.worker = WorkerPageStore(self.kv)
        self.manager = TieredBlocks(2, 256, (), 1, self.worker.handle, spill_policy="selective",
                                    spill_window=4, spill_audit=True)

    def new(self, rid, value):
        from nanovllm.engine.sequence import Sequence
        seq = Sequence([value] * 256 + [1])
        seq.rid = rid
        return seq

    def start(self, seq):
        self.manager.allocate(seq, self.manager.can_allocate(seq))
        return seq

    def finish(self, seq):
        for i in range(seq.num_cached_tokens // 256, seq.num_blocks):
            self.kv[:, :, seq.block_table[i]].fill_(seq.block(i)[0])
        seq.num_scheduled_tokens = len(seq) - seq.num_cached_tokens
        self.manager.hash_blocks(seq)
        self.manager.deallocate(seq)

    def test_first_revisit_misses_then_repeated_cpu_hits_return_exact_stored_page(self):
        a = self.new(1, 10)
        for _ in range(6):
            self.manager.can_allocate(a)
        self.assertFalse(self.manager.history.requests)
        self.finish(self.start(a))
        self.finish(self.start(self.new(2, 20)))
        first_return = self.start(self.new(3, 10))
        self.assertEqual(first_return.num_cached_tokens, 0)
        self.finish(first_return)
        stats = self.manager.cache_stats()
        self.assertEqual((stats["d2h_pages"], stats["skipped_then_recomputed_tokens"]), (0, 256))
        self.finish(self.start(self.new(4, 30)))
        for i in range(2):
            recovered = self.start(self.new(5 + 2*i, 10))
            self.assertEqual(recovered.last_admission_cpu_pages, 1)
            self.assertTrue((self.kv[:, :, recovered.block_table[0]] == 10).all().item())
            self.manager.deallocate(recovered)  # cancel before touching the suffix
            self.finish(self.start(self.new(6 + 2*i, 40+i)))
        stats = self.manager.cache_stats()
        self.assertEqual(stats["h2d_bytes"], 2 * self.kv[:, :, 0].nbytes)
        self.assertEqual(stats["unused_stores"], stats["unused_evicted"] + stats["unused_at_end"])
        self.assertFalse(self.manager.used_block_ids)

    def test_preemption_same_sequence_is_not_observed_again_after_window_expiry(self):
        initial = self.new(91, 8)
        self.finish(self.start(initial))
        for i in range(4):
            self.finish(self.start(self.new(100+i, 30+i)))
        self.assertNotIn(initial.rid, self.manager.history.requests)
        self.finish(self.start(initial))
        self.assertNotIn(initial.rid, self.manager.history.requests)

    def test_unreachable_or_replaced_ancestor_blocks_store_and_tail_recalculates(self):
        bm = self.manager
        from nanovllm.engine.sequence import Sequence
        seq = Sequence([2] * 256 + [6] * 256 + [4])
        root, child = tuple(bm.prompt_keys(seq))
        self.assertEqual(tuple(bm.prompt_keys(Sequence([2] * 256))), ())
        other_root, other_child = bm.prompt_keys(Sequence([3] * 256 + [6] * 256 + [4]))
        self.assertNotEqual((root, child), (other_root, other_child))
        self.assertNotEqual(child, other_child)
        for rid in (1, 2):
            bm.history.observe(rid, (root, child))
        child_block = bm.blocks[1]
        child_block.update(child, seq.block(1))
        bm.spill(child_block)
        self.assertEqual(bm.skipped_ancestor, 1)
        # Saving child to our one-slot host tier would displace its only ancestor.
        from engine.cpu_prefix_cache import HostPage
        bm.cpu[root] = HostPage(tuple(seq.block(0)), 0, 1)
        bm.spill(child_block)
        self.assertEqual(bm.skipped_ancestor, 2)
        self.assertEqual(list(bm.cpu), [root])
        self.assertEqual(bm.transfer_events, [])

    def test_lost_epoch_cannot_reuse_parent_or_cpu_content(self):
        from engine.cpu_prefix_cache import TieredBlocks
        from engine.worker_pages import WorkerPageStore
        bm = self.manager
        first = self.new(2, 10)
        self.finish(self.start(first))
        self.finish(self.start(self.new(3, 10)))
        self.finish(self.start(self.new(4, 20)))
        self.assertTrue(bm.cpu)
        bm.invalidate()
        with self.assertRaisesRegex(RuntimeError, "restart"):
            bm.can_allocate(self.new(5, 10))
        fresh_worker = WorkerPageStore(self.kv)
        fresh = TieredBlocks(2, 256, (), 1, fresh_worker.handle, spill_policy="selective")
        self.assertNotEqual(fresh.info["epoch"], bm.info["epoch"])
        self.assertFalse(fresh.history.requests)
        self.assertEqual(fresh.can_allocate(first), 0)

    def test_later_unrelated_eviction_can_temporarily_hide_a_previously_valid_child(self):
        from nanovllm.engine.sequence import Sequence
        seq = Sequence([2] * 256 + [6] * 256 + [1])
        bm = self.manager
        root, child = bm.prompt_keys(seq)
        for rid in (1, 2):
            bm.history.observe(rid, [root, child])
        for gid, key in enumerate((root, child)):
            bm.blocks[gid].update(key, seq.block(gid))
            bm.hash_to_block_id[key] = gid
        bm.spill(bm.blocks[1])
        # Its ancestor was GPU-resident when the host copy was published.
        self.assertIn(child, bm.cpu)
        for rid in range(3, 7):
            bm.history.observe(rid, [])
        self.assertEqual(bm._allocate_block(), 0)
        self.assertNotIn(root, bm.hash_to_block_id)
        self.assertIn(child, bm.cpu)
        self.assertEqual(bm.matches(seq), [])


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("nanovllm", "aiohttp", "transformers")),
                     "serving environment required")
class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_sse_endpoint_passes_spill_policy_to_lane_allocator(self):
        from types import SimpleNamespace
        from aiohttp.test_utils import TestClient, TestServer
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from engine.stream_api import Service, application
        from engine.worker_pages import WorkerPageStore
        cfg = SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=1024, eos=3,
                              num_kvcache_blocks=2, kvcache_block_size=256, max_model_len=512)
        worker = WorkerPageStore(torch.zeros(2, 2, 2, 256, 2, 2))
        async def infer(lane, batch, prefill):
            return [2] * len(batch)  # exercise serving and tier protocol, no model execution
        service = Service(cfg, 1, infer, cpu_pages=1, spill_policy="selective",
                          cache_exchange=lambda lane, cmd: worker.handle(cmd))
        raw = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "b": 2, "c": 3}, unk_token="[UNK]"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]")
        async with TestClient(TestServer(application(service, tok))) as client:
            for word in ("a", "b", "a", "c", "a"):
                response = await client.post("/generate", json={"prompt": " ".join([word] * 257),
                                                               "max_tokens": 1})
                self.assertEqual(response.status, 200)
                self.assertIn("event: done", await response.text())
            bm = service.schedulers[0].block_manager
            self.assertEqual((bm.cache_stats()["d2h_pages"], bm.cache_stats()["h2d_pages"]), (1, 1))
            self.assertEqual(bm.cache_stats()["history_requests"], 5)
            metrics = await (await client.get("/metrics")).json()
            self.assertEqual((metrics["completed"], metrics["cancelled"]), (5, 0))


if __name__ == "__main__":
    unittest.main()
