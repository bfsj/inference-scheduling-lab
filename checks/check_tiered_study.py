"""Recompute the paired result from request timestamps and acknowledged transfers."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from engine.workload import fingerprint
from experiments.replay import p95
from experiments.tiered_study import ARMS, BUDGET, GAP_MS, ORDERS, PAGE, TTFT_MS, session_trace


def require(condition, label):
    if not condition:
        raise ValueError(label)


def check_trace(path, seed):
    expected, forced, tags = session_trace(seed)
    items = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    require(len(items) == len(expected), "trace length")
    for item, req, tag in zip(items, expected, tags, strict=True):
        require((item["id"], item["cohort"], item["arrival_ms"], tuple(item["prompt"]),
                 item["output_tokens"], item["forced_output"]) ==
                (req.id, req.cohort, req.arrival_ms, req.prompt, req.output_tokens, forced[req.id]),
                f"trace changed at {req.id}")
        require(all(item[k] == v for k, v in tag.items()), f"visit identity changed at {req.id}")
    return expected, forced


def check_case(case, trace, forced, page_bytes):
    stats, rows = case["stats"], case["rows"]
    require(len(rows) == len(trace) and case["trace_sha256"] == fingerprint(trace), "trace mismatch")
    require(stats["accepted"] == len(trace) and stats["completed"] == len(trace)
            and stats["rejected"] == stats["cancelled"] == 0, "closed replay accounting")
    require(stats["max_scheduled_tokens"] <= BUDGET, "step budget")
    ttft = {name: [] for name in ("cold", "return_short", "return_long")}
    intervals, last, met = [], 0, 0
    gpu_hits = cpu_hits = prefill = repeated = revisit_miss_tokens = 0
    all_gpu_hits = all_cpu_hits = 0
    for row, req in zip(rows, trace, strict=True):
        require((row["id"], row["cohort"], row["arrival_ms"]) == (req.id, req.cohort, req.arrival_ms),
                "request identity")
        times, ids = row["token_times_ms"], row["output_ids"]
        require(len(times) == len(ids) == req.output_tokens and all(math.isfinite(t) for t in times)
                and times == sorted(times) and times[0] >= req.arrival_ms, "token timeline")
        require(len(row["model_argmax_ids"]) == req.output_tokens, "missing model predictions")
        if case["mode"] == "fixed":
            require(ids == forced[req.id], "teacher-forced history")
        else:
            require(ids == row["model_argmax_ids"], "greedy output differs from collected predictions")
        latency = times[0] - req.arrival_ms
        gaps = [b - a for a, b in zip(times, times[1:])]
        ttft[req.cohort].append(latency)
        intervals.extend(gaps)
        met += latency <= TTFT_MS and max(gaps, default=0) <= GAP_MS
        last = max(last, times[-1])
        gpu, cpu = row["gpu_hit_pages"], row["cpu_hit_pages"]
        require(0 <= gpu and 0 <= cpu and (gpu + cpu) * PAGE < len(req.prompt), "first-admission hits")
        if req.cohort != "cold":
            common_pages = 1 if req.cohort == "return_short" else 3
            revisit_miss_tokens += (common_pages - gpu - cpu) * PAGE
        gpu_hits += gpu
        cpu_hits += cpu
        for receipt in row["admissions"]:
            actual = len(receipt["worker_cached_page_ids"])
            require(actual * PAGE == receipt["worker_cached_tokens"] and
                    actual == receipt["gpu_hit_pages"] + receipt["cpu_hit_pages"], "worker page receipt")
            all_gpu_hits += receipt["gpu_hit_pages"]
            all_cpu_hits += receipt["cpu_hit_pages"]
        prefill += row["prefill_tokens"]
        repeated += row["recomputed_tokens"]
    require(stats["slo_met"] == met and math.isclose(stats["goodput_req_s"], met * 1000 / last)
            and math.isclose(stats["itl_p95_ms"], p95(intervals)), "worker/recomputed SLO mismatch")
    d2h = h2d = unused = 0
    cache = stats["cpu_cache_by_replica"]
    for lane, events in enumerate(stats["transfer_events_by_replica"]):
        if not events and not case["cpu_pages"]:
            continue
        lane_stats = cache[lane]
        lane_d2h = sum(e["bytes"] for e in events if e["direction"] == "D2H")
        lane_h2d = sum(e["bytes"] for e in events if e["direction"] == "H2D")
        require(all(e["direction"] in ("D2H", "H2D") and e["bytes"] == page_bytes and e["order"] == n
                    for n, e in enumerate(events)), "transfer size, direction or sequence")
        require(lane_stats["valid"] and lane_stats["resident_cpu_pages"] <= case["cpu_pages"] and
                (lane_d2h, lane_h2d) == (lane_stats["d2h_bytes"], lane_stats["h2d_bytes"]), "worker byte ledger")
        d2h += lane_d2h
        h2d += lane_h2d
        unused += lane_stats["unused_stores"]
    if not case["cpu_pages"]:
        require(cpu_hits == d2h == h2d == 0, "host traffic in disabled arm")
    require(all_gpu_hits == stats["all_admissions_gpu_hit_pages"] and
            all_cpu_hits == stats["all_admissions_cpu_hit_pages"], "all admissions vs worker totals")
    require(all_cpu_hits * page_bytes == h2d, "CPU admission receipts vs completed restores")
    return dict(goodput_req_s=met * 1000 / last, cold_ttft_p95_ms=p95(ttft["cold"]),
                short_return_ttft_p95_ms=p95(ttft["return_short"]), long_return_ttft_p95_ms=p95(ttft["return_long"]),
                return_ttft_p95_ms=p95(ttft["return_short"] + ttft["return_long"]), itl_p95_ms=p95(intervals),
                met=met, accepted=stats["accepted"], rejected=stats["rejected"], cancelled=stats["cancelled"],
                first_gpu_pages=gpu_hits, first_cpu_pages=cpu_hits, all_gpu_hit_pages=all_gpu_hits,
                all_cpu_hit_pages=all_cpu_hits, d2h_bytes=d2h, h2d_bytes=h2d,
                unused_stores=unused, prefill_tokens=prefill, preemption_recompute_tokens=repeated,
                revisit_uncached_prefix_tokens=revisit_miss_tokens)


def band(values):
    return dict(median=median(values), min=min(values), max=max(values), rounds=values)


def check(root):
    env = json.loads((root / "environment.json").read_text())
    trace, forced = check_trace(root / "trace.jsonl", env["seed"])
    require(hashlib.sha256((root / "trace.jsonl").read_bytes()).hexdigest() == env["trace_file_sha256"],
            "frozen trace file hash")
    require(env["page_bytes"] == 36 * 1024**2 and env["step_budget"] == BUDGET and
            (env["ttft_target_ms"], env["max_gap_target_ms"]) == (TTFT_MS, GAP_MS), "configuration changed")
    require((root.parent / "OK").is_file(), "dual-GPU monitor did not certify completion")
    samples = [json.loads(s) for s in (root.parent / "gpu.jsonl").read_text().splitlines()]
    baseline = [s for s in samples if s["phase"] == "baseline"]
    require(len(baseline) >= 15 and all(s["idle"] for s in baseline)
            and all(not s["external"] for s in samples), "dirty GPU monitor window")
    monitored = set(env["visible_devices"].split(","))
    require(len(monitored) == 2 and all(k.startswith("GPU-") for k in monitored), "need two physical UUIDs")
    for sample in samples:
        cards = [c for c in sample["cards"] if c["uuid"] in monitored]
        require(len(cards) == 2 and all(p["ours"] for p in sample["compute"] if p["gpu_uuid"] in monitored),
                "unattributed computing on a selected GPU")
        if sample["phase"] == "baseline":
            require(all(int(c["utilization.gpu"]) == 0 for c in cards), "busy baseline")
    report = {}
    for pages in env["gpu_pages"]:
        fixed = {i: [] for i in range(4)}
        free = {}
        for trial, order in enumerate((*ORDERS, ORDERS[0]), 1):
            mode = "fixed" if trial <= 4 else "free"
            for arm in order:
                case = json.loads((root / f"{pages}-{mode}-{trial}-{arm}.json").read_text())
                require((case["trial"], case["mode"], case["pages"], case["arm"], case["router"],
                         case["cpu_pages"]) == (trial, mode, pages, arm, ARMS[arm][0],
                         env["cpu_pages"] if ARMS[arm][1] else 0), "arm mismatch")
                require(any(s["phase"] == "run" and case["start_unix"] <= s["start"] <= case["end_unix"]
                            for s in samples), "formal case has no GPU monitoring sample")
                metrics = check_case(case, trace, forced, env["page_bytes"])
                if mode == "fixed":
                    fixed[arm].append(metrics)
                else:
                    free[arm] = [r["output_ids"] for r in case["rows"]]
        arms, contrasts, differences = {}, {}, {}
        for arm, rounds in fixed.items():
            arms[str(arm)] = {k: band([r[k] for r in rounds]) for k in rounds[0]}
        for first, second in ((1, 0), (3, 2), (2, 0), (3, 1)):
            contrasts[f"{first}-{second}"] = {k: band([a[k] - b[k] for a, b in zip(fixed[first], fixed[second])])
                                               for k in fixed[first][0]}
            offsets = [next((i+1 for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
                       for a, b in zip(free[first], free[second], strict=True)]
            differences[f"{first}-{second}"] = dict(exact=offsets.count(None), total=len(offsets),
                                                    first_difference_1based_by_request=offsets)
        report[str(pages)] = dict(arm_metrics=arms, paired_differences=contrasts,
                                  free_generation=differences)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--trace-only", action="store_true")
    p.add_argument("--expect", type=Path, help="compare the reconstructed summary with an archived summary")
    args = p.parse_args()
    if args.trace_only:
        trace, _ = check_trace(args.directory / "trace.jsonl", 17)
        print(len(trace), fingerprint(trace))
    else:
        result = check(args.directory)
        if args.expect:
            require(result == json.loads(args.expect.read_bytes()), "archived summary differs from reconstruction")
            print("OK: 32 performance cases and eight free-generation cases")
        else:
            print(json.dumps(result, indent=2))
