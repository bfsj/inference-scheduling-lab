import importlib.util
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from multiprocessing import Pipe
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from checks.check_tiered_study import check_case, check_trace
from engine.workload import fingerprint
from experiments.tiered_study import ARMS, BUDGET, GAP_MS, TTFT_MS, freeze_trace


class TieredReplayTests(unittest.TestCase):
    def test_multi_turn_trace_repeats_the_exact_previous_reply(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            original, _ = freeze_trace(root, 17)
            restored, replies = check_trace(root / "trace.jsonl", 17)
            self.assertEqual(original, restored)
        last = {}
        for req in restored:
            sid = req.prompt[0]
            if req.cohort != "cold":
                previous = last[sid]
                expected = previous.prompt + tuple(replies[previous.id])
                self.assertEqual(req.prompt[:len(expected)], expected)
                self.assertGreater(len(req.prompt), len(expected))
            last[sid] = req

    @unittest.skipUnless(importlib.util.find_spec("nanovllm"), "optional pinned nano-vLLM")
    def test_two_worker_wire_protocol_all_arms_and_first_divergence_inputs(self):
        # Exercise the real worker message loop, tier control plane, CPU tensor transfers,
        # fixed histories and greedy receipts. This fixture supplies no GPU timings.
        import torch
        from engine import nano_worker
        from experiments.replica_bench import receive, replay
        from experiments.tiered_study import session_trace

        class TokenFixture:
            def __init__(self, cfg, device, pages):
                self.block_size = 256
                self.kv_cache = torch.zeros((2, 2, pages, self.block_size, 1, 1), dtype=torch.bfloat16)

            def run(self, sequences, prefill):
                return [77] * len(sequences)

        original, replies, _ = session_trace()
        requests = [replace(r, arrival_ms=r.arrival_ms / 8) for r in original]
        cfg = SimpleNamespace(max_num_batched_tokens=BUDGET, max_num_seqs=16, max_model_len=1024,
                              num_kvcache_blocks=8, kvcache_block_size=256, eos=-1,
                              hf_config=SimpleNamespace(dtype=torch.bfloat16))
        with patch.object(nano_worker, "ReplicaRunner", TokenFixture), patch.object(nano_worker, "Config",
                return_value=cfg), patch.object(torch.cuda, "get_device_properties",
                return_value=SimpleNamespace(name="CPU fixture")), ThreadPoolExecutor(max_workers=2) as pool:
            pairs = [Pipe() for _ in range(2)]
            clients = [a for a, _ in pairs]
            jobs = [pool.submit(nano_worker.worker, worker, lane, "fixture", 8)
                    for lane, (_, worker) in enumerate(pairs)]
            try:
                for client in clients:
                    receive(client, "ready")
                for idx, (router, enabled) in enumerate(ARMS):
                    with self.subTest(router=router, enabled=enabled):
                        rows = []
                        forced = None if idx == 0 else replies
                        stats, tokens = replay(requests, clients, cfg, "guarded", router, TTFT_MS,
                            GAP_MS, rows, chunk_budget=BUDGET, record_times=True, audit_admission=True,
                            cpu_pages=32 if enabled else 0, forced_outputs=forced)
                        for row, outputs in zip(rows, tokens, strict=True):
                            row["output_ids"] = outputs
                            self.assertEqual(row["model_argmax_ids"], [77] * len(outputs))
                        case = dict(stats=stats, rows=rows, cpu_pages=32 if enabled else 0,
                                    trace_sha256=fingerprint(requests), mode="fixed" if forced else "free")
                        metrics = check_case(case, requests, replies, 2 * 2 * 256 * 2)
                        if enabled:
                            self.assertGreater(metrics["h2d_bytes"], 0)
                            self.assertGreater(metrics["first_cpu_pages"], 0)
            finally:
                for client in clients:
                    client.send(None)
                    client.close()
                for job in jobs:
                    job.result(timeout=10)
