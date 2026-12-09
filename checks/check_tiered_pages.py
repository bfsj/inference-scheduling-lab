"""Audit the complete dual-replica transfer ledger using the pinned worker's page hash.

With the pinned nano-vLLM checkout on PYTHONPATH, run:
  python -Bs -m checks.check_tiered_pages path/to/dual01/joint
This reads archived results on CPU. It neither launches workers nor runs a GPU benchmark.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import inspect
import json
from pathlib import Path


PAGE = 256
PAGE_BYTES = 36 * 1024**2
PINNED = "bb823b3e06983d71485a8e1f23715ebd87d98ef8"
MANAGER_SHA = "d0240374f589eaa85c4c7923b8970f2635ab7bc73adc5044fa2d273955b54242"
CONTRASTS = ((1, 0), (3, 2), (2, 0), (3, 1))
ARMS = (("work", False), ("capacity", False), ("work", True), ("capacity", True))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def page_keys(prompt, manager):
    previous = -1
    keys = []
    for offset in range(0, ((len(prompt)-1)//PAGE)*PAGE, PAGE):
        previous = manager.compute_hash(prompt[offset:offset+PAGE], previous)
        keys.append(previous)
    return keys


def inspect_lane(case, lane, reqs, keys, epochs):
    events = case["stats"]["transfer_events_by_replica"][lane]
    meta = case["stats"]["cpu_cache_by_replica"][lane]
    rows = {r["id"]: r for r in case["rows"] if r["lane"] == lane}
    totals = Counter(worker_tier_instances=0, admissions=0, gpu_hit_pages=0, cpu_hit_pages=0,
                     stores=0, restores=0, stored_bytes=0, restored_bytes=0, unused_stores=0)
    slots, reads, restores = {}, {}, defaultdict(list)
    if case["cpu_pages"]:
        epoch = meta["epoch"]
        require(epoch not in epochs, "worker epoch was reused across lanes/arms/rounds")
        epochs.add(epoch)
        totals["worker_tier_instances"] += 1
        require(meta["valid"] and meta["page_bytes"] == PAGE_BYTES, "invalid CPU tier geometry")
    else:
        require(not events and not meta, "disabled CPU tier has a ledger")
    accessible = {key for prefix in keys.values() for key in prefix}
    last_generation = 0
    for i, e in enumerate(events):
        slot, generation, key, physical = e["slot"], e["generation"], e["page_hash"], e["page"]
        ident = slot, generation, key
        require(e["rid"] in rows and e["epoch"] == epoch and e["order"] == i
                and e["bytes"] == PAGE_BYTES and 0 <= slot < case["cpu_pages"]
                and 0 <= physical < case["pages"], "invalid page exchange identity or byte count")
        if e["direction"] == "D2H":
            # rid identifies the allocating request. The evicted page can belong to a different request.
            require(key in accessible and generation > last_generation, "invalid outgoing prefix/generation")
            last_generation = generation
            slots[slot] = ident
            reads[ident] = 0
            totals["stores"] += 1
            totals["stored_bytes"] += e["bytes"]
        else:
            require(e["direction"] == "H2D" and slots.get(slot) == ident, "invalid or stale H2D source")
            reads[ident] += 1
            restores[e["rid"]].append((physical, key))
            totals["restores"] += 1
            totals["restored_bytes"] += e["bytes"]
    totals["unused_stores"] = sum(not n for n in reads.values())
    if case["cpu_pages"]:
        require((len(slots), totals["stored_bytes"], totals["restored_bytes"], totals["unused_stores"]) ==
                (meta["resident_cpu_pages"], meta["d2h_bytes"], meta["h2d_bytes"], meta["unused_stores"]),
                "slot occupancy, unused stores or directional byte ledger disagrees")
    for rid, row in rows.items():
        pending = iter(restores[rid])
        require(row["admissions"], f"missing worker receipt for request {rid}")
        for i, ack in enumerate(row["admissions"]):
            physical = ack["worker_cached_page_ids"]
            gpu, cpu = ack["gpu_hit_pages"], ack["cpu_hit_pages"]
            require(ack["epoch"] == i and len(physical) == gpu + cpu and
                    len(physical) == len(set(physical)) and len(physical)*PAGE == ack["worker_cached_tokens"],
                    "worker receipt page count or logical identity disagrees")
            verified = set()
            for _ in range(cpu):
                event = next(pending, None)
                require(event is not None and event[0] in physical, "restore not in this admission receipt")
                gid, key = event
                pos = physical.index(gid)
                require(gid not in verified and pos < len(keys[rid]) and key == keys[rid][pos],
                        "restored worker page has wrong offset or chained input hash")
                verified.add(gid)
            totals["admissions"] += 1
            totals["gpu_hit_pages"] += gpu
            totals["cpu_hit_pages"] += cpu
        require(next(pending, None) is None, "extra restore without an admission")
        if reqs[rid]["cohort"] == "cold":
            require(row["gpu_hit_pages"] == row["cpu_hit_pages"] == 0, "cross-case or accidental cold hit")
    require(totals["cpu_hit_pages"] == totals["restores"], "worker CPU hits differ from H2D count")
    return totals


def compare(left, right):
    counts = Counter()
    exact = 0
    for a,b in zip(left,right,strict=True):
        first = next((i for i,(x,y) in enumerate(zip(a,b,strict=True),1) if x != y), None)
        if first is None:
            exact += 1
        else:
            counts[first] += 1
    return dict(exact=exact, total=len(left), first_difference_step_counts=dict(sorted(counts.items())))


def run(directory):
    from nanovllm.engine.block_manager import BlockManager
    source = Path(inspect.getfile(BlockManager))
    require(sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == MANAGER_SHA,
            "wrong pinned nano-vLLM block manager source")
    env = json.loads((directory/"environment.json").read_bytes())
    require(env["nano_commit"] == PINNED and (directory.parent/"OK").is_file(),
            "wrong backend identity or incomplete dual-GPU monitor")
    trace_file = (directory/"trace.jsonl").read_bytes()
    require(sha256(trace_file).hexdigest() == env["trace_file_sha256"], "trace file has changed")
    reqs = [json.loads(line) for line in trace_file.splitlines()]
    require(len(reqs) == 128 and all(r["id"] == i for i,r in enumerate(reqs)), "wrong frozen trace")
    keys = {r["id"]:page_keys(r["prompt"], BlockManager) for r in reqs}
    epochs, pressures, full = set(), {}, Counter()
    cases = 0
    for pages in env["gpu_pages"]:
        sums = Counter()
        outputs = {}
        for trial in range(1,6):
            mode = "free" if trial == 5 else "fixed"
            for arm, (router, enabled) in enumerate(ARMS):
                case = json.loads((directory/f"{pages}-{mode}-{trial}-{arm}.json").read_bytes())
                require((pages,trial,mode,arm,router,env["cpu_pages"] if enabled else 0) ==
                        (case["pages"],case["trial"],case["mode"],case["arm"],case["router"],case["cpu_pages"]),
                        "wrong case identity")
                rows = case["rows"]
                for row, req in zip(rows, reqs, strict=True):
                    expected = row["model_argmax_ids"] if mode == "free" else req["forced_output"]
                    require(row["id"] == req["id"] and row["output_ids"] == expected and
                            len(row["model_argmax_ids"]) == req["output_tokens"] and row["lane"] in (0,1),
                            "teacher history, output budget or request identity disagrees")
                outputs[trial,arm] = [r["model_argmax_ids"] for r in rows]
                both = Counter()
                for lane in (0,1):
                    both.update(inspect_lane(case,lane,reqs,keys,epochs))
                require(both["admissions"] == case["stats"]["total_admissions"] and
                        both["gpu_hit_pages"] == case["stats"]["all_admissions_gpu_hit_pages"] and
                        both["cpu_hit_pages"] == case["stats"]["all_admissions_cpu_hit_pages"],
                        "cross-lane admission accounting mismatch")
                sums.update(both)
                cases += 1
        comparisons = {}
        for a,b in CONTRASTS:
            comparisons[f"{a}-{b}"] = dict(fixed_model_argmax=[
                compare(outputs[t,a],outputs[t,b]) for t in range(1,5)],
                free_model_output=compare(outputs[5,a],outputs[5,b]))
        pressures[pages] = dict(ledger=dict(sums), comparisons=comparisons)
        full.update(sums)
    require(cases == 40 and len(epochs) == 40, "incomplete cross-over or tier instances")
    return dict(cases=cases, distinct_worker_epochs=len(epochs), page_bytes=PAGE_BYTES, nano_commit=PINNED,
                block_manager_sha256=MANAGER_SHA, trace_file_sha256=env["trace_file_sha256"],
                byte_evidence="complete transfer sizes and identities; not per-transfer payload digests",
                by_gpu_pages=pressures, total=dict(full))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(run(parser.parse_args().directory), indent=2))
