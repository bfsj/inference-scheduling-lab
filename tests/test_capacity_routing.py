import asyncio
import importlib.util
import threading
import unittest
from contextlib import asynccontextmanager
from multiprocessing import Pipe
from types import SimpleNamespace


def config(pages=6):
    return SimpleNamespace(num_kvcache_blocks=pages, max_num_seqs=16, eos=-1,
                           max_model_len=1024, max_num_batched_tokens=256, kvcache_block_size=256)


@unittest.skipUnless(importlib.util.find_spec("nanovllm"), "optional nano-vLLM environment")
class CapacityTests(unittest.TestCase):
    def test_one_and_three_pages_queue_and_capacity_independently(self):
        from experiments.route_examples import examples
        data = examples()
        for case, lane in (("idle", 1), ("queued_on_long_match", 0), ("page_pressure_on_long_match", 0)):
            with self.subTest(case=case):
                entry = data[case]
                d = entry["capacity"]
                self.assertEqual([c["gpu_reclaimable_hits"] for c in d["candidates"]], [1, 3])
                self.assertEqual(d["lane"], lane)
                self.assertEqual(entry["allocated_pages"], (1, 3)[lane])
        self.assertEqual(data["idle"]["work_lane"], 0)
        self.assertTrue(data["queued_on_long_match"]["capacity"]["candidates"][1]["fits"])
        self.assertFalse(data["page_pressure_on_long_match"]["capacity"]["candidates"][1]["fits"])

    def test_final_block_collision_pending_transfers_and_pinned_pages(self):
        from nanovllm.engine.sequence import Sequence
        from engine.capacity_routing import capacity_decision
        from experiments.replica_bench import MeasuredScheduler
        s = MeasuredScheduler(config(), True)
        m = s.block_manager
        prompt = [1]*256 + [2]*256 + [3]*256 + [4]
        source = Sequence(prompt)
        m.allocate(source, 0)
        source.num_scheduled_tokens = len(source)
        m.hash_blocks(source)
        pages = source.block_table.copy()
        def read(ids=prompt):
            return capacity_decision(0, [0], [s], ids)["candidates"][0]
        self.assertEqual(read()["gpu_pinned_hits"], 3)
        self.assertEqual(read(prompt[:-1])["gpu_pinned_hits"], 2)
        self.assertEqual(read()["needed_free_pages"], 1)
        # Only the slots this in-flight step can still write must be hidden.
        source.num_cached_tokens, source.num_scheduled_tokens = 256, 256
        s.running.append(source)
        self.assertEqual(read()["gpu_pinned_hits"], 1)
        self.assertEqual(read()["unavailable_pages"], 1)
        s.running.clear()
        m.deallocate(source)
        self.assertEqual(read()["needed_free_pages"], 4)
        before = list(m.free_block_ids)
        m.transferring = {pages[1]}
        self.assertEqual(read()["gpu_reclaimable_hits"], 1)
        self.assertEqual(read()["free_pages"], 5)
        m.transferring.clear()
        m.blocks[pages[1]].token_ids = [77]*256
        self.assertEqual(read()["gpu_reclaimable_hits"], 1)
        self.assertEqual(list(m.free_block_ids), before)

    def test_fifo_survives_no_capacity_and_will_not_bypass(self):
        from nanovllm.engine.sequence import Sequence
        from experiments.replica_bench import Ingress, MeasuredScheduler
        s = MeasuredScheduler(config(4), True)
        pool = s.block_manager
        active = Sequence([1]*700)
        pool.allocate(active, 0)
        q = Ingress("capacity")
        first, second = Sequence([2]*500), Sequence([3])
        for i, seq in enumerate((first, second)):
            seq.rid = i
            self.assertEqual(q.put(seq, [s], [0]), [])
        self.assertIsNone(first.route_arrival["lane"])
        self.assertEqual(second.route_arrival["lane"], 0)
        pool.deallocate(active)
        self.assertEqual(q.drain([s], [0]), [first, second])
        self.assertEqual(list(s.waiting), [first, second])

    def test_work_and_capacity_restore_through_the_same_worker_protocol(self):
        import torch
        from engine.worker_pages import WorkerPageStore
        from engine.workload import Request
        from experiments.replica_bench import replay
        # Same transport/serialization and CPU slot implementation as the CUDA worker.
        # A CPU tensor plus deterministic token emitter isolates routing and page accounting.
        for mode in ("work", "capacity"):
            with self.subTest(mode=mode):
                channel, end = Pipe()
                store = WorkerPageStore(torch.ones((2, 1, 4, 256, 1, 2)))
                def serve():
                    with end:
                        while (message := end.recv()) is not None:
                            if message[0] == "prefix_pages":
                                end.send(("page_ack", store.handle(message)))
                            else:
                                _, seqs, _ = message
                                cached = [s.num_cached_tokens for s in seqs]
                                end.send(("audited_tokens", dict(ids=[5]*len(seqs), cached_tokens=cached,
                                    cached_page_ids=[s.block_table[:n//256] for s,n in zip(seqs,cached)])))
                thread = threading.Thread(target=serve)
                thread.start()
                try:
                    trace = [Request(i, i*50, "cold" if i < 4 else "return",
                                     tuple([key]*256+[99]), 2)
                             for i, key in enumerate((10, 11, 12, 13, 10))]
                    forced = {r.id: [7, 8] for r in trace}
                    rows = []
                    stats, tokens = replay(trace, [channel], config(4), "guarded", mode, 250, 100,
                                           rows, chunk_budget=256, cpu_pages=8, forced_outputs=forced)
                    self.assertEqual(tokens, [[7, 8]]*5)
                    self.assertEqual(rows[-1]["cpu_hit_pages"], 1)
                    self.assertEqual(rows[-1]["worker_cached_tokens"], 256)
                    self.assertEqual(rows[-1]["model_argmax_ids"], [5, 5])
                    self.assertEqual(rows[-1]["prefill_tokens"], 1)
                    self.assertGreater(stats["cpu_cache_by_replica"][0]["h2d_bytes"], 0)
                finally:
                    channel.send(None)
                    thread.join(2)
                    channel.close()


@unittest.skipUnless(importlib.util.find_spec("nanovllm") and importlib.util.find_spec("aiohttp"),
                     "optional serving environment")
class CapacityHttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_service_uses_shared_capacity_fifo_and_releases_cancelled_head(self):
        from aiohttp import web
        from engine.stream_api import Service
        steps = asyncio.Queue()
        async def infer(lane, batch, prefill):
            gate = asyncio.get_running_loop().create_future()
            steps.put_nowait((batch, gate))
            return await gate
        svc = Service(config(4), 1, infer, router="capacity", limit=3)
        async with asynccontextmanager(svc.lifecycle)(None):
            active = svc.submit([1]*700, 1)
            batch, gate = await asyncio.wait_for(steps.get(), 3)
            head = svc.submit([2]*500, 1)
            tail = svc.submit([3], 1)
            self.assertEqual(svc.metrics()["ingress_waiting"], 2)
            with self.assertRaises(web.HTTPTooManyRequests):
                svc.submit([4], 1)
            svc.cancel(head.rid)
            self.assertEqual(tail.lane, 0)
            svc.cancel(tail.rid)
            svc.cancel(active.rid)
            gate.set_result([5]*len(batch))
