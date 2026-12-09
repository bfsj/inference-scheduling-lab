"""Tensor and allocator regressions. CPU tensors exercise the same strided page copies."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class WorkerCopyTests(unittest.TestCase):
    def test_all_layers_strided_round_trip_and_stale_identity(self):
        import torch
        from engine.worker_pages import WorkerPageStore

        kv = torch.arange(2 * 3 * 4 * 8 * 2 * 4).reshape(2, 3, 4, 8, 2, 4).to(torch.bfloat16)
        tier = WorkerPageStore(kv)
        info = tier.handle(("prefix_pages", "reset", 1))
        expected = kv[:, :, 1].clone()
        self.assertFalse(kv[:, :, 1].is_contiguous())
        epoch = info["epoch"]
        saved = tier.handle(("prefix_pages", "store", epoch, 0, 1, 66, 1))
        kv[:, :, 1].zero_()
        untouched = kv[:, :, 2].clone()
        read = tier.handle(("prefix_pages", "restore", epoch, 0, 1, 66, 3))
        self.assertTrue(torch.equal(kv[:, :, 3], expected))
        self.assertTrue(torch.equal(kv[:, :, 2], untouched))
        self.assertEqual(saved["bytes"], read["bytes"])
        self.assertEqual(read["bytes"], expected.nbytes)
        tier.handle(("prefix_pages", "store", epoch, 0, 2, 11, 1))
        with self.assertRaisesRegex(ValueError, "slot identity"):
            tier.handle(("prefix_pages", "restore", epoch, 0, 1, 66, 2))
        after = tier.handle(("prefix_pages", "reset", 0))
        self.assertEqual((after["host_bytes"], after["staging_bytes"]), (0, 0))
        with self.assertRaisesRegex(ValueError, "epoch"):
            tier.handle(("prefix_pages", "restore", epoch, 0, 2, 11, 2))


@unittest.skipUnless(importlib.util.find_spec("nanovllm") and importlib.util.find_spec("torch"),
                     "requires pinned nano-vLLM and torch")
class CpuTierTests(unittest.TestCase):
    def setUp(self):
        import torch
        from engine.cpu_prefix_cache import TieredBlocks
        from engine.worker_pages import WorkerPageStore
        self.kv = torch.zeros(2, 2, 3, 256, 2, 2)
        self.worker = WorkerPageStore(self.kv)
        self.manager = TieredBlocks(3, 256, (), 2, self.exchange)
        self.failed_ack = False

    def exchange(self, command):
        if command[1] in ("store", "restore"):
            page = command[-1]
            self.assertIn(page, self.manager.transferring)
            self.assertNotIn(page, self.manager.free_block_ids)
            if command[1] == "store":
                self.assertEqual(self.manager.blocks[page].ref_count, 0)
            if self.failed_ack:
                self.worker.handle(command)
                raise TimeoutError("injected lost ack")
        return self.worker.handle(command)

    def seq(self, tokens):
        from nanovllm.engine.sequence import Sequence
        seq = Sequence(tokens)
        self.manager.allocate(seq, self.manager.can_allocate(seq))
        return seq

    def complete(self, seq):
        start = seq.num_cached_tokens // 256
        for i, gid in enumerate(seq.block_table[start:], start):
            self.kv[:, :, gid].fill_(seq.block(i)[0])
        seq.num_scheduled_tokens = len(seq) - seq.num_cached_tokens
        self.manager.hash_blocks(seq)
        self.manager.deallocate(seq)

    def test_two_page_restore_output_bytes_shared_refs_and_cancel(self):
        import torch
        a = [3]*256 + [5]*256 + [7]
        self.complete(self.seq(a))
        self.complete(self.seq([4]*256 + [6]*256 + [8]))
        restored = self.seq(a)
        self.assertEqual((restored.last_admission_gpu_pages, restored.last_admission_cpu_pages), (0, 2))
        for gid, value in zip(restored.block_table, (3, 5)):
            self.assertTrue(torch.all(self.kv[:, :, gid] == value).item())
        self.manager.deallocate(restored)  # cancellation before suffix executes
        self.assertEqual((len(self.manager.used_block_ids), len(self.manager.free_block_ids)), (0, 3))
        again = self.seq(a)
        self.assertEqual((again.last_admission_gpu_pages, again.last_admission_cpu_pages), (2, 0))
        self.manager.deallocate(again)
        stats = self.manager.cache_stats()
        self.assertEqual(stats["h2d_bytes"], 2 * self.kv[:, :, 0].nbytes)
        self.assertEqual(stats["unused_stores"], stats["d2h_pages"] - 2)

    def test_shared_live_page_not_spilled_and_last_block_recomputed(self):
        from nanovllm.engine.sequence import Sequence
        first = self.seq([3]*256 + [9])
        first.num_scheduled_tokens = len(first)
        self.manager.hash_blocks(first)
        second = self.seq([3]*256 + [7])
        shared = first.block_table[0]
        self.assertEqual(self.manager.blocks[shared].ref_count, 2)
        self.manager.deallocate(first)
        replacement = self.seq([10])
        self.assertNotIn(shared, replacement.block_table)
        self.assertFalse(self.manager.transfer_events)
        self.manager.deallocate(second)
        self.manager.deallocate(replacement)
        self.assertEqual(self.manager.can_allocate(Sequence([3]*256)), 0)
        # A partially computed/cancelled page was never published in hash_blocks.
        abandoned = self.seq([8]*256+[2])
        self.manager.deallocate(abandoned)
        self.assertEqual(self.manager.can_allocate(Sequence([8]*256+[1])), 0)

    def test_lost_ack_poison_and_no_leaked_physical_page(self):
        from nanovllm.engine.sequence import Sequence
        self.complete(self.seq([3]*256+[5]*256+[7]))
        self.failed_ack = True
        with self.assertRaisesRegex(TimeoutError, "lost ack"):
            self.seq([4]*256+[6]*256+[8])
        self.assertFalse(self.manager.valid)
        self.assertFalse(self.manager.cpu)
        self.assertFalse(self.manager.used_block_ids)
        self.assertEqual(len(self.manager.free_block_ids), 3)
        with self.assertRaisesRegex(RuntimeError, "restart"):
            self.manager.can_allocate(Sequence([3]*256+[9]))

    def test_cpu_pool_full_unused_eviction_and_collision_content_check(self):
        from nanovllm.engine.sequence import Sequence
        for v in (1, 3, 5, 7):
            self.complete(self.seq([v]*256 + [v+1]*256 + [9]))
        stats = self.manager.cache_stats()
        self.assertEqual(stats["resident_cpu_pages"], 2)
        self.assertGreater(stats["evicted"], 0)
        self.assertEqual(stats["unused_stores"], stats["d2h_pages"])
        h = next(iter(self.manager.cpu))
        self.assertFalse(self.manager.cpu_lookup(h, [-100]*256))
        self.assertEqual(self.manager.can_allocate(Sequence([1]*256+[9])), 0)

    def test_worker_restart_requires_fresh_scheduler_and_no_previous_residency(self):
        from nanovllm.engine.sequence import Sequence
        from engine.cpu_prefix_cache import TieredBlocks
        from engine.worker_pages import WorkerPageStore
        self.complete(self.seq([3]*256+[5]*256+[7]))
        self.complete(self.seq([4]*256+[6]*256+[8]))
        old = self.manager
        self.assertGreater(len(old.cpu), 0)
        before = old.info["epoch"]
        old.invalidate()  # service worker EOF
        with self.assertRaisesRegex(RuntimeError, "restart"):
            old.can_allocate(Sequence([4]*256+[6]*256+[9]))
        self.worker = WorkerPageStore(self.kv.zero_())
        self.manager = TieredBlocks(3, 256, (), 2, self.exchange)
        self.assertNotEqual(self.manager.info["epoch"], before)
        self.assertEqual(self.manager.can_allocate(Sequence([3]*256+[5]*256+[9])), 0)
        self.assertEqual(self.manager.can_allocate(Sequence([4]*256+[6]*256+[9])), 0)


if __name__ == "__main__":
    unittest.main()
