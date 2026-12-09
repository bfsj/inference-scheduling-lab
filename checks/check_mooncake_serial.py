"""Cross-check the serial ledger against nano-vLLM's allocator, on CPU tensors."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from experiments.mooncake_trace import TraceRequest
from experiments.spill_trace_replay import ARMS, Lane


def play(allocator, req, tokens):
    from nanovllm.engine.sequence import Sequence

    seq = Sequence(tokens)
    seq.rid = req.line_id
    num_hits = allocator.can_allocate(seq)
    if num_hits < 0:
        raise ValueError("frozen eligible request failed isolated serial allocation")
    allocator.allocate(seq, num_hits)
    gpu_hits = getattr(seq, "last_admission_gpu_pages", num_hits)

    def populate(count):
        seq.num_scheduled_tokens = count
        allocator.hash_blocks(seq)
        seq.num_cached_tokens += count
        seq.num_scheduled_tokens = 0

    while seq.num_cached_tokens < len(seq):
        populate(min(128, len(seq) - seq.num_cached_tokens))
    for step, token in enumerate(req.output_tokens()):
        if step:
            allocator.may_append(seq)
            populate(1)
        seq.append_token(token)
    allocator.deallocate(seq)
    return num_hits, gpu_hits


def check(requests, gpu_slots=160, cpu_slots=32):
    from nanovllm.engine.block_manager import BlockManager
    import torch
    from engine.cpu_prefix_cache import TieredBlocks
    from engine.worker_pages import WorkerPageStore
    from experiments.replica_bench import route_request

    report = {}
    for arm in ARMS:
        lanes = [Lane(gpu_slots, cpu_slots, arm, 32) for _ in range(2)]
        states = []
        for _ in lanes:
            if arm == "off":
                allocator = BlockManager(gpu_slots, 256)
            else:
                # Preserve slot counts, page length and transfer implementation, reduce
                # layer/head geometry so this allocator test runs entirely on CPU.
                kv = torch.zeros(2, 1, gpu_slots, 256, 1, 1, dtype=torch.bfloat16, device="cpu")
                worker = WorkerPageStore(kv)
                allocator = TieredBlocks(gpu_slots,256,(),cpu_slots,worker.handle,spill_policy=arm)
            states.append(SimpleNamespace(block_manager=allocator,waiting=[],running=[]))
        examined = 0
        for req in requests:
            if not req.runnable:
                continue
            examined += 1
            rid = req.line_id
            ids = req.tokens()
            keys = req.page_keys(include_last_full=True)
            key = BlockManager.compute_hash(ids[:256]) if len(ids)>256 else None
            chosen = route_request("work",rid,[0,0],states,ids[:256],key,len(ids))
            first = keys[0] if len(ids)>256 else None
            simulated = min(range(2),key=lambda i:(first not in lanes[i].gpu,(i-rid)%2))
            if chosen != simulated:
                raise ValueError(f"different work route at {rid}")
            allocator = states[chosen].block_manager
            actual_hits = play(allocator, req, ids)
            lane = lanes[chosen]
            predicted = lane.run(rid,len(ids),req.output_length,keys)
            if predicted != actual_hits or list(lane.free) != list(allocator.free_block_ids):
                raise ValueError(f"allocator diverged at {arm}, request {rid}: {predicted} vs {actual_hits}")
            if arm != "off":
                real = allocator.cache_stats()
                ledger = lane.finish()
                pairs = (("d2h_pages","stores"),("h2d_pages","restores"),
                         ("unused_stores","unused"),("resident_cpu_pages","resident"))
                ledger["unused"] = ledger["unread_at_eviction"] + ledger["unread_at_end"]
                ledger["resident"] = len(lane.host)
                if any(real[a] != ledger[b] for a,b in pairs):
                    raise ValueError(f"tier generations diverged at {arm}, request {rid}: {real} vs {ledger}")
        report[arm] = dict(requests=examined,
                           d2h=sum(lane.counts["stores"] for lane in lanes),
                           h2d=sum(lane.counts["restores"] for lane in lanes))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args = parser.parse_args()
    # Two consecutive A observations qualify both complete pages. Three slots
    # force B to displace A on lane 1; the fifth request for A restores both.
    tiny = [TraceRequest("conversation",i,i,513,1,(block,20+i))
            for i,block in enumerate((1,1,3,4,1),1)]
    small = check(tiny,3,2)
    if small["all"]["h2d"] != 2 or small["selective"]["h2d"] != 2:
        raise ValueError("hand-calculated two-page restore differs")
    print("hand",json.dumps(small,sort_keys=True))
    for dataset in ("conversation","toolagent"):
        path = args.directory/f"{dataset}-window.jsonl"
        result = check([TraceRequest.from_window(json.loads(s)) for s in path.read_bytes().splitlines()])
        print(dataset,json.dumps(result,sort_keys=True))
