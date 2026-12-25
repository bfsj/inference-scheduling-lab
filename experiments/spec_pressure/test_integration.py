"""CPU-only scheduler boundary tests. Mock allocation, not policy or skip.guard."""
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    from pressure_scheduler import AsyncScheduler, PressureScheduler
    from policy import History
except ModuleNotFoundError as exc:
    if exc.name != "vllm":
        raise
    PressureScheduler = None
finally:
    del sys.path[0]


class Waiting(list):
    def peek_request(self):
        return self[0]


def req(prompt, output=0, computed=0):
    return NS(num_prompt_tokens=prompt, num_output_tokens=output,
              num_computed_tokens=computed)


def scheduler(mode, blocks=64):
    s = PressureScheduler.__new__(PressureScheduler)
    s.mode, s.label, s.last, s.hist = mode, "test-" + mode, 1, {}
    s.log = io.StringIO()
    s.scheduler_config = NS(long_prefill_token_threshold=1024, async_scheduling=True)
    s.adaptive_long_prefill_threshold = True
    s.cache_config = NS(block_size=16, enable_prefix_caching=False)
    s.vllm_config = NS(
        scheduler_config=s.scheduler_config, cache_config=s.cache_config,
        use_v2_model_runner=False, kv_transfer_config=None,
        speculative_config=NS(method="draft_model", disable_padded_drafter_batch=False),
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1,
                           data_parallel_size=1))
    s.kv_cache_manager = NS(block_pool=NS(num_gpu_blocks=blocks,
                                          get_num_free_blocks=lambda: blocks - 4))
    return s


def visible(s, running, waiting):
    s.requests = {**running, **waiting}
    s.running = list(running.values())
    s.waiting = Waiting(waiting.values())
    for rid in s.requests:
        s.hist.setdefault(rid, History())


@unittest.skipIf(PressureScheduler is None, "requires vLLM V1; no GPU needed")
class SchedulerBoundary(unittest.TestCase):
    def step(self, s, allocation, cap, *, raw=4, verify=None, finished=(),
             preempted=(), resumed=()):
        out = NS(num_scheduled_tokens=allocation, num_spec_tokens_to_schedule=raw,
                 scheduled_spec_decode_tokens=verify or {}, finished_req_ids=set(finished),
                 preempted_req_ids=set(preempted),
                 scheduled_cached_reqs=NS(resumed_req_ids=set(resumed)))
        calls = []
        before = s.log.tell()

        def allocate(current, throttle_prefills):
            self.assertTrue(throttle_prefills)
            self.assertEqual(current.scheduler_config.long_prefill_token_threshold,
                             cap or 1024)
            self.assertEqual(current.adaptive_long_prefill_threshold, not cap)
            calls.append("allocate")
            current._update_after_schedule(out)
            return out

        def advance(current, result):
            # V1 must receive the chosen width before it creates placeholders.
            self.assertIs(result, out)
            calls.append((result.num_spec_tokens_to_schedule, result._skip_marker))
            self.assertEqual(result.scheduled_spec_decode_tokens, verify or {})
            for rid, n in allocation.items():
                current.requests[rid].num_computed_tokens += n

        with patch.object(AsyncScheduler, "schedule", allocate), \
                patch.object(AsyncScheduler, "_update_after_schedule", advance):
            self.assertIs(s.schedule(throttle_prefills=True), out)
        self.assertEqual(s.scheduler_config.long_prefill_token_threshold, 1024)
        self.assertTrue(s.adaptive_long_prefill_threshold)
        row = json.loads(s.log.getvalue()[before:])
        self.assertEqual(calls, ["allocate", (row["next_k"],
                                             (row["skip_seq"], row["skip_requested"]))])
        self.assertEqual(row["cap"], cap)
        return row

    def test_cross_capacity_while_verifying_then_drain_and_resume(self):
        for mode in ("gate", "both"):
            with self.subTest(mode=mode):
                s = scheduler(mode, blocks=30)
                d = req(31, 1, 31)
                visible(s, {"d": d}, {"waiting": req(417)})
                cap = 384 if mode == "both" else 0
                # Exactly 2 + 27 pages. Fewer *free* pages is not a breach.
                a = self.step(s, {"d": 1}, cap)
                self.assertEqual((a["pages"], a["usable"], a["waiting"]), (29, 29, 1))
                self.assertFalse(a["pressure"] or a["skip_requested"])
                d.num_output_tokens += 1
                b = self.step(s, {"d": 3}, 0, verify={"d": [17, 19]})
                self.assertEqual((b["pages"], b["reason"], b["next_k"], b["verify"]),
                                 (30, "capacity", 0, [2]))
                self.assertTrue(b["pressure"] and b["skip_requested"])
                self.assertFalse(b["skip_forced"] or b["limited"])
                # Pressure lifted. A preempted request still has missing KV.
                new = req(385)
                visible(s, {"d": d}, {"new": new})
                c = self.step(s, {"new": 16}, 0, finished=["waiting"], preempted=["d"])
                self.assertTrue(c["candidate"] and c["debt"] and c["skip_forced"])
                self.assertFalse(c["pressure"] or c["limited"])
                self.assertEqual((c["reason"], c["skip_debt"], c["preempted"]),
                                 ("drain", 2, ["d"]))
                visible(s, {"new": new}, {})
                e = self.step(s, {"new": 16}, 0, finished=["d"])
                self.assertEqual((e["skip_debt"], e["next_k"]), (1, 0))
                # Aborted IDs can disappear without a nonempty finished step.
                visible(s, {"clean": req(31, 1, 31)}, {"later": req(417)})
                f = self.step(s, {"clean": 1}, cap)
                self.assertTrue(f["skip_resumed"])
                self.assertEqual((f["next_k"], f["skip_debt"], f["bypass"]), (2, 0, False))

    def test_old_guard_and_split_when_no_long_input_is_allocated(self):
        for mode in ("guard", "split", "both", "konly"):
            for prompt in (0, 7):
                with self.subTest(mode=mode, prompt=prompt):
                    s = scheduler(mode)
                    visible(s, {"d": req(31, 1, 31), "short": req(15)}, {"long": req(417)})
                    allocation = {"d": 1, **({"short": prompt} if prompt else {})}
                    row = self.step(s, allocation, 0 if mode == "konly" else 384)
                    self.assertEqual(row["pre"], prompt)
                    self.assertEqual(row["limited"], mode == "guard")
                    self.assertEqual(row["next_k"], 1 if mode == "guard" else 2)

    def test_partial_long_input_and_independent_controls(self):
        for mode, cap, k in (("adapt", 0, 2), ("block", 384, 2), ("konly", 0, 1),
                             ("split", 384, 1), ("both", 384, 1), ("guard", 384, 1)):
            with self.subTest(mode=mode):
                s = scheduler(mode)
                visible(s, {"d": req(31, 1, 31), "long": req(800, computed=399)}, {})
                row = self.step(s, {"d": 1, "long": 384}, cap, resumed=["long"])
                self.assertEqual((row["pre_i"], row["pre"], row["resumed"]),
                                 ([0, 384], 384, ["long"]))
                self.assertEqual((row["next_k"], row["limited"]), (k, k == 1))
                # Only 17 prompt tokens remain, below the candidate trigger.
                tail = self.step(s, {"d": 1, "long": 17}, 0)
                self.assertEqual((tail["pre"], tail["limited"], tail["next_k"]), (17, False, 2))

    def test_table_keeps_upstream_zero_without_worker_skip(self):
        s = scheduler("table", blocks=30)
        visible(s, {"d": req(31, 2, 32)}, {"long": req(417)})
        row = self.step(s, {"d": 1}, 0, raw=0)
        self.assertTrue(row["pressure"])
        self.assertEqual((row["next_k"], row["skip_requested"], row["reason"]),
                         (0, False, "upstream"))

    def test_allocator_failure_restores_thresholds(self):
        s = scheduler("split")
        visible(s, {"d": req(31, 1, 31)}, {"long": req(417)})
        with patch.object(AsyncScheduler, "schedule", side_effect=RuntimeError("allocator")):
            with self.assertRaisesRegex(RuntimeError, "allocator"):
                s.schedule()
        self.assertEqual(s.scheduler_config.long_prefill_token_threshold, 1024)
        self.assertTrue(s.adaptive_long_prefill_threshold)
        self.assertEqual(s.log.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
