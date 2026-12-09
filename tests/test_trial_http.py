"""Real loopback SSE, CPU-backed worker page copies, deterministic inference fixture."""

import asyncio
import hashlib
import importlib.util
import json
import unittest
from types import SimpleNamespace


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in
                         ("aiohttp", "nanovllm", "tokenizers", "torch", "transformers")),
                     "optional CPU serving environment")
class TrialHttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_after_trial_restore_releases_pages_and_serves_again(self):
        import torch
        from aiohttp.test_utils import TestClient, TestServer
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast
        from engine.stream_api import Service, application
        from engine.worker_pages import WorkerPageStore

        cfg = SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=1024, eos=3,
                              num_kvcache_blocks=2, kvcache_block_size=256, max_model_len=512)
        kv = torch.zeros((2, 2, 2, 256, 2, 2), dtype=torch.int32, device="cpu")
        worker = WorkerPageStore(kv)
        layout = torch.arange(kv[:, :, 0].numel(), dtype=kv.dtype).reshape(kv[:, :, 0].shape)
        expected_a = layout + 100000
        expected_digest = hashlib.sha256(expected_a.contiguous().numpy().tobytes()).hexdigest()
        restore_digests = []
        cached_prefills = []
        decode_started, finish_decode = asyncio.Event(), asyncio.Event()

        def exchange(lane, cmd):
            if cmd[1] == "restore":
                before = worker.handle(("prefix_pages", "digest", cmd[-1]))["sha256"]
            ack = worker.handle(cmd)
            if cmd[1] == "restore":
                after = worker.handle(("prefix_pages", "digest", cmd[-1]))["sha256"]
                restore_digests.append((ack["page_hash"], before, after))
            return ack

        async def infer(lane, batch, prefill):
            seq, = batch
            if prefill:
                if seq.num_cached_tokens:
                    cached_prefills.append((seq.rid, seq.num_cached_tokens,
                                            seq.last_admission_cpu_pages,
                                            worker.handle(("prefix_pages", "digest",
                                                           seq.block_table[0]))["sha256"]))
                # Homogeneous prompt tokens give each prefix a distinct, checkable tensor.
                # Populate only positions the scheduler requested. A cache hit skips page 0.
                for start in range(seq.num_cached_tokens, seq.num_prompt_tokens, 256):
                    gid = seq.block_table[start // 256]
                    count = min(256, seq.num_prompt_tokens - start)
                    kv[:, :, gid, :count].copy_(layout[:, :, :count] + 100000 * seq[start])
            else:
                decode_started.set()
                await asyncio.wait_for(finish_decode.wait(), 10)
            return [2]

        service = Service(cfg, 1, infer, cpu_pages=32, spill_policy="trial",
                          cache_exchange=exchange)
        bm = service.schedulers[0].block_manager
        raw = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "b": 2, "c": 3}, unk_token="[UNK]"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]")

        async def until(predicate):
            async def wait():
                while not predicate():
                    await asyncio.sleep(.005)
            await asyncio.wait_for(wait(), 3)

        async with TestClient(TestServer(application(service, tok))) as client:
            async def post(word, maximum):
                response = await client.post("/generate", json={
                    "prompt": " ".join([word] * 257), "max_tokens": maximum})
                self.assertEqual(response.status, 200)
                return response

            async def complete(word):
                response = await post(word, 1)
                body = await asyncio.wait_for(response.text(), 3)
                events = [line for line in body.splitlines() if line.startswith("event:")]
                self.assertEqual(events, ["event: token", "event: done"])

            await complete("a")
            await complete("b")
            key = bm.compute_hash([1] * 256)
            self.assertIn(key, bm.trial.ancestors)
            self.assertEqual(bm.cache_stats()["trial_stores"], 1)
            entry = bm.cpu[key]
            self.assertEqual(worker.versions[entry.slot], (entry.generation, key))
            self.assertTrue(torch.equal(worker.host[entry.slot], expected_a))
            try:
                response = await post("a", 8)
                rid = int(response.headers["X-Request-ID"])
                first = await asyncio.wait_for(response.content.readuntil(b"\n\n"), 3)
                self.assertIn(b"event: token\n", first)
                await asyncio.wait_for(decode_started.wait(), 3)
                self.assertEqual(cached_prefills, [(rid, 256, 1, expected_digest)])
                self.assertNotIn(key, bm.trial.ancestors)
                self.assertEqual(bm.cache_stats()["trial_promotions"], 1)
                response.close()
                await until(lambda: service.cancelled == 1)
                self.assertIn(rid, service.inflight)
                held = [block.ref_count for block in bm.blocks]
                self.assertEqual(held, [1, 1])
                self.assertEqual(list(bm.free_block_ids), [])
            finally:
                finish_decode.set()
            await until(lambda: not service.active)
            after_cancel = await (await client.get("/metrics")).json()
            self.assertEqual((after_cancel["completed"], after_cancel["cancelled"]), (2, 1))
            self.assertFalse(service.inflight)
            self.assertEqual([block.ref_count for block in bm.blocks], [0, 0])
            self.assertEqual(sorted(bm.free_block_ids), [0, 1])
            self.assertFalse(bm.used_block_ids)
            # Force another physical recycle, then restore A again from the same mature slot.
            await complete("c")
            await complete("a")
            self.assertEqual([(n, pages, digest) for _, n, pages, digest in cached_prefills],
                             [(256, 1, expected_digest)] * 2)
            attempts = [e for e in bm.transfer_events if e["page_hash"] == key]
            self.assertEqual([e["direction"] for e in attempts], ["D2H", "H2D", "H2D"])
            self.assertEqual({(e["epoch"], e["slot"], e["generation"], e["bytes"]) for e in attempts},
                             {(worker.epoch, entry.slot, entry.generation, worker.page_bytes)})
            self.assertEqual(len(restore_digests), 2)
            for recorded_key, before, after in restore_digests:
                self.assertEqual((recorded_key, after), (key, expected_digest))
                self.assertNotEqual(before, after)
            self.assertEqual(bm.cache_stats()["trial_promotions"], 1)
            final = await (await client.get("/metrics")).json()
            self.assertEqual((final["completed"], final["cancelled"], final["active"]), (4, 1, 0))
            self.assertEqual((final["replicas"][0]["pinned"], final["replicas"][0]["free"]), (0, 2))
            print(json.dumps(dict(device=str(kv.device), page_bytes=worker.page_bytes,
                                  prefix_hash=key, restored_prefills=cached_prefills,
                                  digest_before_after=restore_digests, held_after_disconnect=held,
                                  after_cancel=after_cancel["replicas"][0], completed=final["completed"],
                                  cancelled=final["cancelled"], active=final["active"],
                                  final_replica=final["replicas"][0],
                                  a_transfers=[{k: e[k] for k in ("rid", "direction", "epoch", "slot",
                                                                   "generation", "page", "bytes")}
                                               for e in attempts]), sort_keys=True))
