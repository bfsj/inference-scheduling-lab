"""Locate first-response delays on the same host. Run after collection, no GPU.

Avoid adding P95s from different requests. The additive comparison uses the
same IDs in each arm. No asynchronous step durations are summed.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from slo_report import audit, data, lines, require
from workloads import EXPANDED

STAGES = ("entry", "waiting", "processing", "delivery")
TOTAL = ("first",) + STAGES


def decompose(tag, rows, records):
    """All reported intervals in ms. Wall-aligned engine and client clock samples."""
    index, first_work, first_result, events = {}, {}, {}, defaultdict(list)
    prefix = "cmpl-" + tag + "-req-"
    for rec in records:
        if rec["kind"] == "arrive" and rec["rid"].startswith(prefix):
            rid = int(rec["rid"][len(prefix):].split("-")[0])
            require(rid not in index, "duplicate engine arrival")
            index[rid] = rec
        if rec["kind"] != "step":
            continue
        for req in rec["work"]:
            if req.startswith(prefix) and req not in first_result:
                first_work.setdefault(req, rec)
                events[req].append(rec["seq"])
        for req in rec["emitted"]:
            if req.startswith(prefix):
                first_result.setdefault(req, rec)
    require(len(index) == len(rows) and set(index) == {r["id"] for r in rows},
            "request IDs differ across clocks")
    scheduled = sorted((s["start"],s["running"]) for s in records if s["kind"] == "step")
    starts = [stamp for stamp,_ in scheduled]
    out = {}
    for row in rows:
        rid = row["id"]
        arrival = index[rid]
        req = arrival["rid"]
        begin, end = first_work[req], first_result[req]
        require(begin["seq"] <= end["seq"] and req in end["work"], "unordered result")
        # Same-host wall clock for cross-process boundaries. The measured SSE
        # duration uses perf_counter; delivery is the remaining component.
        first = row["events"][0][0]
        queued = scheduled[bisect_left(starts,arrival["t"]):bisect_left(starts,begin["start"])]
        item = dict(first=first, entry=1000*(arrival["t"]-row["start"]),
                    waiting=1000*(begin["start"]-arrival["t"]),
                    processing=1000*(end["t"]-begin["start"]),
                    delivery=first-1000*(end["t"]-row["start"]),
                    first_seq=begin["seq"], output_seq=end["seq"],
                    schedules=len(events[req]), occupied_at_start=begin["running"],
                    prior_nonempty_steps=len(queued),
                    prior_full_concurrency=sum(n==16 for _,n in queued))
        require(min(item[k] for k in STAGES) >= -1., "inconsistent host clocks (>1 ms)")
        require(abs(sum(item[k] for k in STAGES)-first) < .001, "unbalanced interval")
        out[rid] = item
    return out


def summary(by_id):
    key = sorted(by_id, key=lambda rid: (by_id[rid]["first"], rid))[math.ceil(.95*len(by_id))-1]
    return dict(p95_id=key, p95_request=by_id[key],
                late_before_scheduled=sum(v["entry"]+v["waiting"] > 250 for v in by_id.values()),
                late_by_callback=sum(v["first"]-v["delivery"] > 250 for v in by_id.values()),
                late_at_client=sum(v["first"] > 250 for v in by_id.values()),
                mean={k:mean(r[k] for r in by_id.values()) for k in TOTAL})


def contrast(a, b):
    require(set(a) == set(b) and len(a), "different comparison cohorts")
    delta = {k:[b[r][k]-a[r][k] for r in a] for k in TOTAL}
    return dict(mean_ms={k:mean(v) for k,v in delta.items()},
                median_ms={k:median(v) for k,v in delta.items()},
                slower={k:sum(d>0 for d in v) for k,v in delta.items()})


def analyze(root, prefix=False, detail=False, long_only=False):
    report = audit(root,prefix)
    require(not report["stock"], "need recorded engine boundaries")
    if long_only:
        require(report["inputs"] in ("long-input","finish-input","boundary-input"),"need an extended workload")
    all_rows = defaultdict(list)
    for row in lines(root,"steps.jsonl"):
        all_rows[row.get("case")].append(row)
    cells, by_id, pairs = {}, {}, {}
    for tag, metrics in report["cells"].items():
        rows = data(root,tag+".json")
        v = decompose(tag,rows,all_rows[tag])
        if long_only:
            require({q["id"] for q in rows if q["input_tokens"]>512}==set(EXPANDED),
                    "unexpected long-input IDs")
            v = {i:v[i] for i in EXPANDED}
        by_id[tag] = v
        cells[tag] = dict(valid=metrics["valid_arrival"], **summary(v))
        if not long_only:
            require(cells[tag]["p95_request"]["first"] == metrics["ttft_p95_ms"],"wrong P95 request")
    for key, comparison in report["comparisons"].items():
        rd,rate,arms = key.split("-",2)
        oth,base = arms.split("-minus-")
        if comparison["valid_arrival"]:
            pairs[key] = contrast(by_id[f"{rd}-{rate}-{base}"],by_id[f"{rd}-{rate}-{oth}"])
    return dict(cells=cells,pairs=pairs,**({"requests":by_id} if detail else {}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--prefix",action="store_true")
    p.add_argument("--long-only",action="store_true",
                   help="only the same eight 887-token prompts; P95 is their maximum")
    p.add_argument("--detail",action="store_true",help="include all per-request boundaries in JSON")
    opt = p.parse_args()
    result = analyze(opt.root,opt.prefix,opt.detail,opt.long_only)
    if opt.detail:
        print(json.dumps(result,indent=2))
    else:
        print("case,valid,P95-ID,first,entry,waiting,processing,delivery,late-before-first-work,late-at-client")
        for case,s in result["cells"].items():
            print(case,s["valid"],s["p95_id"],*(f"{s['p95_request'][k]:.3f}" for k in TOTAL),
                  s["late_before_scheduled"],s["late_at_client"],sep=",")
        print("pair,mean delta over matched IDs in ms,"+",".join(TOTAL))
        for name,m in result["pairs"].items():
            print(name,"mean",*(f"{m['mean_ms'][k]:+.3f}" for k in TOTAL),sep=",")
