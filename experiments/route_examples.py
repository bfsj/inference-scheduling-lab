"""Deterministic allocator-level examples, without model inference or GPU timing."""

import json
from types import SimpleNamespace

from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

from engine.capacity_routing import capacity_decision
from experiments.replica_bench import PAGE, MeasuredScheduler, route_request


def examples():
    config = SimpleNamespace(num_kvcache_blocks=6, max_num_seqs=16, eos=-1,
                             max_num_batched_tokens=1024, kvcache_block_size=PAGE)
    prompt = [1] * PAGE + [2] * PAGE + [3] * PAGE + [4]
    results = {}
    for case in ("idle", "queued_on_long_match", "page_pressure_on_long_match"):
        lanes = [MeasuredScheduler(config, True) for _ in range(2)]
        for n, scheduler in zip((1, 3), lanes):
            source = Sequence(prompt[:n * PAGE] + [99])
            bm = scheduler.block_manager
            bm.allocate(source, 0)
            source.num_scheduled_tokens = len(source)
            bm.hash_blocks(source)
            bm.deallocate(source)
        if case == "queued_on_long_match":
            for value in (80, 81):
                # Real page references, two active decodes with declared work left.
                seq = Sequence([value], SamplingParams(max_tokens=24))
                bm.allocate(seq, 0)
                seq.num_cached_tokens = len(seq)
                seq.append_token(value)
                seq.is_prefill = False
                lanes[1].running.append(seq)
        elif case == "page_pressure_on_long_match":
            # Pin three slots without adding estimated queued work. Preserve the
            # three idle matching pages to isolate feasibility from hit count.
            for _ in range(3):
                empty = next(b.block_id for b in bm.blocks if b.ref_count == 0 and b.hash == -1)
                bm.free_block_ids.remove(empty)
                bm.free_block_ids.appendleft(empty)
                bm.allocate(Sequence([91]), 0)
        loads = [len(s.running) + len(s.waiting) for s in lanes]
        decision = capacity_decision(0, loads, lanes, prompt)
        selected = lanes[decision["lane"]].block_manager
        work_lane = route_request("work", 0, loads, lanes, prompt[:PAGE],
                                  selected.compute_hash(prompt[:PAGE]), len(prompt))
        seq = Sequence(prompt)
        hits = selected.can_allocate(seq)
        selected.allocate(seq, hits)
        results[case] = dict(capacity=decision, allocated_pages=seq.num_cached_tokens // PAGE,
                             block_table=seq.block_table.copy(), work_lane=work_lane)
    return results


if __name__ == "__main__":
    print(json.dumps(examples(), indent=2))
