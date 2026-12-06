"""Align the archived NVML samples to each client's scheduled-arrival window."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import gzip
import json
import math
from pathlib import Path


def read_json(path):
    if path.exists():
        return json.loads(path.read_bytes())
    return json.loads(gzip.decompress(path.with_suffix(path.suffix + ".gz").read_bytes()))


def check(root):
    monitor = read_json(root / "monitor/monitor.json")
    protocol = read_json(root / "protocol.json")
    if monitor["device"] != protocol["uuid"] or monitor["exit_code"] != 0 or monitor["blocker"]:
        raise ValueError("monitor did not certify the designated GPU run")
    with gzip.open(root / "monitor/nvml.jsonl.gz", "rt") as source:
        rows = [json.loads(line) for line in source]
    stamps = [row["wall_ns"] for row in rows]
    mono = [row["mono_ns"] for row in rows]
    if any(y <= x for a in (stamps, mono) for x, y in zip(a,a[1:])):
        raise ValueError("sample clock is not monotonic")
    baseline = [row for row in rows if row["stage"] == "baseline"]
    quiet = []
    for r in baseline:
        if r["gpu"] or any(p[1] == "C" for p in r["procs"]):
            quiet.clear()
        else:
            quiet.append(r)
    quiet_seconds = (monitor["child_start_ns"] - quiet[0]["wall_ns"]) / 1e9 if quiet else 0
    if quiet_seconds + 0.05 < monitor["required_quiet_s"]:
        raise ValueError("clean pre-run interval shorter than required")
    run = [r for r in rows if r["stage"] == "run"]
    foreign_compute = {p[0] for r in run for p in r["procs"]
                       if p[1] == "C" and p[-1] not in ("test", "worker")}
    unassigned_busy_samples = [r["wall_ns"] for r in run if r["gpu"] and not
                               any(p[1] == "C" and p[-1] in ("test", "worker") for p in r["procs"])]
    unknown_activity = {p[1] for r in run for p in r["activity"]
                        if p[0]*1000 >= monitor["child_start_ns"] and
                        p[-1] not in ("test","worker") and any(0 < v <= 100 for v in p[2:6])}
    if foreign_compute or unknown_activity:
        raise ValueError(f"activity outside benchmark process tree {foreign_compute} {unknown_activity}")
    intervals = sorted((y-x)/1e6 for x,y in zip(mono,mono[1:]))
    case_stats = []
    for where in ("pilot", "rounds"):
        for case_file in sorted((root/where).glob("*/case.json")):
            case = read_json(case_file)
            data = read_json(case_file.parent / "client.json")
            start = round(data["start_unix"]*1e9)
            end = round(start+data["wall_ms"]*1e6)
            client_end = round(data["end_unix"]*1e9)
            if not (monitor["child_start_ns"] <= case["start_unix_ns"] <= start <= end <=
                    case["end_unix_ns"] <= monitor["child_stop_observed_ns"]):
                raise ValueError(f"case timestamps outside worker/monitor lifetime {case_file}")
            ix = bisect_right(stamps,start)-1
            jx = bisect_left(stamps,max(end,client_end))
            if ix < 0 or jx >= len(stamps) or ix == jx:
                raise ValueError(f"missing samples bracketing {case_file}")
            window = rows[ix:jx+1]
            if not all(r["stage"] == "run" for r in window):
                raise ValueError(f"case outside run window {case_file}")
            deltas = [(b["mono_ns"]-a["mono_ns"])/1e6 for a,b in zip(window,window[1:])]
            case_stats.append(dict(case=case_file.parent.relative_to(root).as_posix(),
                start_ns=start, last_response_ns=end, client_end_ns=client_end,
                sample_count=len(window), max_sampling_gap_ms=max(deltas),
                gpu_utilization_range_pct=[min(r["gpu"] for r in window),max(r["gpu"] for r in window)],
                gpu_memory_range_bytes=[min(r["mem_bytes"] for r in window),max(r["mem_bytes"] for r in window)]))
    graphics = {(p[0], p[3], p[-1]) for r in run for p in r["procs"] if p[1]=="G"}
    compute = {(p[0], p[3], p[-1]) for r in run for p in r["procs"] if p[1]=="C"}
    if not case_stats or not compute:
        raise ValueError("missing cases or GPU worker")
    return dict(device=monitor["device"], observed_samples=dict(Counter(r["stage"] for r in rows)),
        required_quiet_s=monitor["required_quiet_s"], measured_quiet_s=quiet_seconds,
        target_sampling_ms=1000*monitor["period_s"], p95_sampling_gap_ms=intervals[math.ceil(.95*len(intervals))-1],
        max_sampling_gap_ms=max(intervals), visible_compute_processes=list(map(list,sorted(compute))),
        visible_graphics_processes=list(map(list,sorted(graphics))), foreign_compute_pids=sorted(foreign_compute),
        foreign_active_pids=sorted(unknown_activity),
        busy_sample_epochs_without_visible_benchmark_compute_pid=unassigned_busy_samples,
        cases=case_stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    result = check(args.directory)
    output = args.directory/"monitor-coverage.json"
    if args.write:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    elif result != read_json(output):
        raise ValueError("archived coverage differs")
    print(f"OK: {len(result['cases'])} measured windows, {result['observed_samples']} NVML samples")
