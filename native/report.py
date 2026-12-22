"""Recompute only from actual request records. Refuse to score partial streams."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from replay import TRACE


def p95(xs):
    ordered = sorted(xs)
    return ordered[math.ceil(len(ordered)*.95)-1]


def token_ids(row):
    return [token for _, ids in row["events"] for token in ids]


def summarize(rows, trace, *, sse=False):
    if [r["id"] for r in rows] != [r["id"] for r in trace]:
        raise ValueError("Incomplete or reordered trace")
    lags, long_gaps, short_ttft, passed = [], [], [], 0
    merged_events = merged_streams = 0
    for row, req in zip(rows, trace):
        events = row["events"]
        count = len(token_ids(row))
        if (len(events) < 2 or any(not ids for _, ids in events)
                or count != req["max_tokens"]
                or row["input_tokens"] != len(req["token_ids"])
                or row["usage"]["completion_tokens"] != count):
            raise ValueError("Incomplete stream or inconsistent token counts")
        merged = sum(len(ids) > 1 for _, ids in events)
        if merged and not sse:
            raise ValueError("Client did not observe one event per token, cannot infer max gap")
        merged_events += merged
        merged_streams += bool(merged)
        times = [t for t, _ in events]
        if not all(math.isfinite(t) and 0 <= t <= row["e2e_ms"] for t in times) or times != sorted(times):
            raise ValueError("Bad timestamp")
        gap = max(b-a for a,b in zip(times, times[1:]))
        if req["max_tokens"] == 128:
            long_gaps.append(gap)
        else:
            short_ttft.append(times[0])
        passed += int(times[0] <= 250 and gap <= 100)
        lags.append(row["lag_ms"])
    duration = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    return dict(gap_source="sse" if sse else "one_token_per_event",
                merged_events=merged_events, merged_streams=merged_streams,
                long_max_gap_p95_ms=p95(long_gaps), short_ttft_p95_ms=p95(short_ttft),
                passed=passed, goodput_rps=passed/duration,
                lag_p95_ms=p95(lags), lag_max_ms=max(lags),
                valid_arrival=p95(lags) <= 10 and max(lags) <= 50)


def report(root, *, sse=False):
    plan = json.loads((root/"plan.json").read_bytes())
    if plan["trace"] != sha256(TRACE.read_bytes()).hexdigest() or plan["smoke"]:
        raise ValueError("Only the frozen full run can be scored")
    if plan["budgets"] != [128,1024,1024,128,128,1024] or plan["rates"] != [2,8,48]:
        raise ValueError("Unexpected paired order or rates")
    trace = json.loads(TRACE.read_bytes())["requests"]
    if Counter(r["max_tokens"] for r in trace) != {128:16, 8:48}:
        raise ValueError("Trace composition changed")
    result = {}
    for rate in plan["rates"]:
        pairs = []
        for i in range(0,6,2):
            arms = {plan["budgets"][j]:json.loads((root/f"{j}-{rate}.json").read_bytes())
                    for j in (i,i+1)}
            stats = {k:summarize(v,trace,sse=sse) for k,v in arms.items()}
            same = sum(token_ids(a) == token_ids(b)
                       for a,b in zip(arms[128],arms[1024]))
            pairs.append(dict(arms=stats, identical_sequences=same))
        valid = all(stats["valid_arrival"] for pair in pairs for stats in pair["arms"].values())
        summary = {}
        if valid:
            for field in ("short_ttft_p95_ms","long_max_gap_p95_ms","passed","goodput_rps"):
                d = [p["arms"][128][field]-p["arms"][1024][field] for p in pairs]
                summary[field] = [min(d), median(d), max(d)]
        result[rate] = dict(pairs=pairs, valid_arrival=valid, delta_128_minus_1024=summary)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--sse", action="store_true",
                        help="Measure gaps between nonempty client events, even when tokens arrive together.")
    args = parser.parse_args()
    print(json.dumps(report(args.root, sse=args.sse), indent=2))
