"""Rebuild matched spill effects from worker receipts and original token timestamps."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median
from tarfile import open as open_tar
from hashlib import sha256

from experiments.replay import p95
from experiments.selective_study import ARMS, ORDERS, workload
from engine.workload import fingerprint


PAGE_BYTES = 36 * 1024**2


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf8") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def verify_lane(stats, events, audits):
    slots = {}
    evicted = d2h = h2d = 0
    previous_generation = 0
    for i, event in enumerate(events):
        check(event["bytes"] == PAGE_BYTES and event["order"] == i and
              event["epoch"] == stats["epoch"], "transfer shape/order/epoch")
        slot, key = event["slot"], (event["generation"], event["page_hash"])
        check(0 <= slot < stats["capacity"], "slot bounds")
        if event["direction"] == "D2H":
            check(key[0] > previous_generation, "generation order")
            previous_generation = key[0]
            if slot in slots and not slots[slot][1]:
                evicted += 1
            slots[slot] = [key, 0]
            d2h += 1
        else:
            check(event["direction"] == "H2D" and slot in slots and key == slots[slot][0], "stale restore")
            slots[slot][1] += 1
            h2d += 1
    tails = sum(not count for key,count in slots.values())
    check((evicted, tails, evicted+tails, d2h, h2d) == (
        stats["unused_evicted"], stats["unused_at_end"], stats["unused_stores"],
        stats["d2h_pages"], stats["h2d_pages"]), "reuse accounting")
    computed = sum(x["action"] == "computed_after_skip" for x in audits)
    check(computed*256 == stats["skipped_then_recomputed_tokens"], "skip recomputation tally")
    check(sum(x["action"] == "skip" for x in audits) == stats["skipped_policy"], "skipped candidates")
    check(h2d*PAGE_BYTES == stats["h2d_bytes"] and d2h*PAGE_BYTES == stats["d2h_bytes"], "transfer bytes")


def metrics(case, requests, arrivals):
    rows, stats = case["rows"],case["stats"]
    check(len(rows) == len(requests) == stats["completed"] == stats["accepted"], "success count")
    check(stats["router"] == "work" and stats["max_scheduled_tokens"] <= 128, "router/step budget")
    check(stats["rejected"] == sum(not a["accepted"] for a in arrivals) and
          len(rows) + stats["rejected"] + stats["cancelled"] == len(arrivals), "arrival accounting")
    check(stats["accepted"] + stats["cancelled"] + stats["rejected"] == stats["arrived"], "outcomes")
    cold, returns, gaps, lane_orders = [],[],[],[[],[]]
    met = all_cpu_hits = all_gpu_hits = 0
    prefill = 0
    for r, req in zip(rows, requests, strict=True):
        check((r["id"],r["cohort"],r["generated"],r["input_tokens"],r["arrival_ms"]) ==
              (req.id,req.cohort,req.output_tokens,len(req.prompt),req.arrival_ms), "request identity")
        ts = r["token_times_ms"]
        check(ts == sorted(ts) and len(ts) == req.output_tokens == len(r["model_argmax_ids"]) and
              ts[0] >= req.arrival_ms and all(math.isfinite(t) for t in ts), "token chronology")
        latency = ts[0] - req.arrival_ms
        itls = [b-a for a,b in zip(ts,ts[1:])]
        (cold if r["cohort"] == "cold" else returns).append(latency)
        gaps.extend(itls)
        met += latency <= 250 and max(itls,default=0) <= 100
        prefill += r["prefill_tokens"]
        for a in r["admissions"]:
            gpu, cpu = a["gpu_hit_pages"], a["cpu_hit_pages"]
            check(len(a["worker_cached_page_ids"]) == gpu+cpu == a["worker_cached_tokens"]//256,
                  "worker page confirmation")
            all_cpu_hits += cpu
            all_gpu_hits += gpu
            lane_orders[r["lane"]].append(a["lane_order"])
    for seq in lane_orders:
        check(sorted(seq) == list(range(len(seq))), "duplicate or missing lane admission")
    last = max(max(r["token_times_ms"][-1] for r in rows), max(a["arrival_ms"] for a in arrivals))
    rate, fraction = met*1000/last, met/len(arrivals)
    check((met, rate, fraction, last) == (stats["slo_met"], stats["goodput_req_s"],
                                        stats["slo_fraction"], stats["replay_wall_ms"]), "SLO accounting")
    check((all_cpu_hits,all_gpu_hits) == (stats["all_admissions_cpu_hit_pages"],stats["all_admissions_gpu_hit_pages"]),
          "hit counts")
    caches = stats["cpu_cache_by_replica"]
    for lane, cache in enumerate(caches):
        transfers, audits = stats["transfer_events_by_replica"][lane], stats["spill_events_by_replica"][lane]
        if case["arm"] == "off":
            check(not cache and not transfers and not audits, "disabled cache")
        else:
            verify_lane(cache,transfers,audits)
    def total(name):
        return sum(c.get(name,0) for c in caches)
    check(total("h2d_pages") == all_cpu_hits, "restored vs actually used")
    return dict(goodput_req_s=rate, slo_fraction=fraction, arrived=len(arrivals), accepted=len(rows),
                rejected=stats["rejected"], cancelled=stats["cancelled"], met=met,
                wall_s=last/1000, cold_count=len(cold), revisit_count=len(returns),
                cold_ttft_p95_ms=p95(cold), revisit_ttft_p95_ms=p95(returns),
                itl_p95_ms=p95(gaps), prefill_tokens=prefill, all_cpu_hits=all_cpu_hits, all_gpu_hits=all_gpu_hits,
                first_cpu_hits=sum(r["admissions"][0]["cpu_hit_pages"] for r in rows),
                first_gpu_hits=sum(r["admissions"][0]["gpu_hit_pages"] for r in rows),
                preemption_recompute_tokens=sum(r["recomputed_tokens"] for r in rows),
                d2h_bytes=total("d2h_bytes"), h2d_bytes=total("h2d_bytes"), stored_pages=total("d2h_pages"),
                restored_pages=all_cpu_hits, used_stores=total("d2h_pages")-total("unused_stores"),
                unused_evicted=total("unused_evicted"), unused_at_end=total("unused_at_end"),
                unused_bytes=total("unused_stores")*PAGE_BYTES, skipped=total("skipped_policy"),
                skipped_then_recomputed_tokens=total("skipped_then_recomputed_tokens"),
                history_mem_bytes=total("history_mem_bytes"), policy_ms=total("policy_ns")/1e6,
                audit_preemptions=stats["preemptions"])


def bands(items):
    result = {}
    for key in items[0]:
        values = [x[key] for x in items]
        if all(v is None for v in values):
            result[key] = None
        else:
            result[key] = dict(rounds=values,median=median(values),min=min(values),max=max(values))
    return result


def dataset(folder, windows, *, arms=ARMS, orders=ORDERS, measure=metrics, contrasts=None):
    name, runs = folder.name, folder/"runs"
    requests, _, arrivals = workload(name,windows)
    trace_sha = fingerprint(requests)
    env = read(runs/"environment.json")
    check(read(runs/"arrivals.json") == arrivals and env["trace_sha256"] == trace_sha, "frozen input")
    check(env["spill_window"] == 32 and env["cpu_pages"] == 32 and env["router"] == "work" and
          env["nano_commit"] == "bb823b3e06983d71485a8e1f23715ebd87d98ef8", "frozen configuration")
    base = folder/"gpu.jsonl"
    if not base.exists():
        with gzip.open(base.with_suffix(".jsonl.gz"), "rb") as f:
            monitors = [json.loads(line) for line in f]
    else:
        monitors = [json.loads(line) for line in base.read_bytes().splitlines()]
    devices = env["visible_devices"].split(",")
    check(len(set(devices))==2 and len(monitors)>15 and (folder/"OK").exists(), "monitor incomplete")
    for n,row in enumerate(monitors):
        cards = [c for c in row["cards"] if c["uuid"] in devices]
        check(len(cards)==2 and not row["external"] and all(p["ours"] for p in row["compute"]
              if p["gpu_uuid"] in devices), "unexpected GPU or external compute")
        check(row["phase"] == ("baseline" if n<15 else "run"), "monitor phase")
        if n < 15:
            check(row["idle"] and all(int(c["utilization.gpu"]) == 0 for c in cards), "nonidle baseline")
    results = {}
    stop = monitors[14]["end"]
    for pages in env["gpu_pages"]:
        by_arm = {a:[] for a in arms}
        for trial,order in enumerate(orders,1):
            for arm in order:
                row = read(runs/f"{pages}-{trial}-{arm}.json.gz")
                check((row["dataset"],row["trial"],row["arm"],row["pages"],row["trace_sha256"]) ==
                      (name,trial,arm,pages,trace_sha), "case identity")
                check(row["start_unix"] >= stop and row["start_unix"]<row["end_unix"] and
                      row["end_unix"] < monitors[-1]["end"]+2, "case order or monitor coverage")
                stop = row["end_unix"]
                by_arm[arm].append(measure(row,requests,arrivals))
        effects = {}
        for left,right in (contrasts or (("selective","all"),("selective","off"),("all","off"))):
            pairs = [{k: x[k]-y[k] if x[k] is not None else None for k in x}
                     for x,y in zip(by_arm[left],by_arm[right],strict=True)]
            effects[f"{left}_minus_{right}"] = bands(pairs)
        results[str(pages)] = dict(arms={k:bands(v) for k,v in by_arm.items()},paired=effects)
    return dict(dataset=name, devices=devices, samples=len(monitors),
                max_sampling_gap_s=max(b["start"]-a["start"] for a,b in zip(monitors,monitors[1:])),
                pressure=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    root = args.directory
    for line in (root/"raw.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        check(sha256((root/name).read_bytes()).hexdigest()==expected, f"remote raw digest: {name}")
    previous = root.parents[1]/"capacity-tiered"
    check((root/"model.sha256").read_text().splitlines()==(previous/"model.sha256").read_text().splitlines(),
          "model differs from development benchmark")
    check(read(root/"nano-source.json")==read(previous/"nano-source.json"), "backend differs from prior release")
    results = {d:dataset(root/d, root.parent/"trace") for d in ("tickets","conversation","toolagent")}
    # Ensure the archived measured version, including the long-context worker, can
    # be identified even after follow-up code changes.
    with open_tar(root/"measured-sources.tar.gz") as source:
        for d in results:
            for name,digest in read(root/d/"runs/environment.json")["source_sha256"].items():
                check(sha256(source.extractfile(name).read()).hexdigest()==digest,name)
    summary = root/"summary.json"
    if args.write:
        summary.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
    else:
        check(read(summary) == results,"stale GPU summary")
    print("OK: 48 paired real-worker runs, three clean dual-GPU windows, byte and arrival ledgers")


if __name__ == "__main__":
    main()
