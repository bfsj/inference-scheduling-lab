"""Recompute the TP=2 comparison from anonymized SSE, scheduler and kernel records."""
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "native"))
from budget import Budget, fit

MODES = {
    "tp-main": ("native", "balanced", "balanced_comm"),
    "tp-long": ("native", "balanced", "balanced_comm", "adaptive"),
    "tp-long-nc": ("native", "balanced"),
    "base2long": ("native",),
}
EXPECTED = {
    "tp-main": 1592, "tp-long": 1648, "tp-matrix": 1590, "tp-matrix-nc": 1591,
    "tp-light": 504, "tp-light-nc": 504, "tp-long-nc": 1648,
}


def records(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def p95(xs):
    return sorted(xs)[math.ceil(0.95 * len(xs)) - 1]


def window(rows, rate):
    assert [int(r["id"]) for r in rows] == list(range(64))
    assert Counter(int(r["output"]) for r in rows) == {8: 48, 128: 16}
    assert len({r["order"] for r in rows}) == 1
    lags = [float(r["lag_ms"]) for r in rows]
    assert p95(lags) <= 10 and max(lags) <= 50
    starts = [float(r["start_ms"]) for r in rows]
    plans = [s - lag - 1000 * i / rate for i, (s, lag) in enumerate(zip(starts, lags))]
    assert max(plans) - min(plans) < 5
    elapsed = (max(float(r["end_ms"]) for r in rows) - min(starts)) / 1000
    first, long_gaps = [], {}
    passed = merged = 0
    for r in rows:
        t = [float(x) for x in r["event_ms"].split()]
        size = int(r["output"])
        assert 2 <= len(t) <= size and t == sorted(t) and t[0] >= 0
        assert t[-1] <= float(r["end_ms"]) - float(r["start_ms"]) + 1
        merged += len(t) < size
        gap = max(b - a for a, b in zip(t, t[1:]))
        first.append(t[0])
        if size == 128:
            long_gaps[int(r["id"])] = gap
        passed += t[0] <= 250 and gap <= 100
    return dict(gap=p95(long_gaps.values()), first=p95(first), passed=passed,
                goodput=passed / elapsed, merged=merged, long_gaps=long_gaps)


def prefills(groups):
    expected = {(run, f"r{i}-{rate}-{mode}", idx): rows[idx]
                for (run, rate, mode, i), rows in groups.items()
                if run != "base2long" for idx in range(4, 64, 8)}
    splits = Counter()
    for row in records("prefills.csv"):
        run, case = row["run"], row["case"]
        req = expected.pop((run, case, int(row["id"])))
        chunks = [int(x) for x in row["chunks"].split("/")]
        assert min(chunks) > 0 and sum(chunks) == int(req["input"]) == int(row["input_length"])
        assert chunks[0] <= int(row["step_tokens"]) <= int(row["cap"])
        assert abs(float(req["event_ms"].split()[0]) - float(row["first_ms"])) < 1e-6
        if len(chunks) > 1:
            splits[run, req["rate"], req["mode"]] += 1
    assert not expected
    assert splits["tp-long", "48", "native"] == 0
    assert splits["tp-long", "48", "balanced"] == 32
    print("tp-long 48: multi-step prefill among 32 extended inputs, native 0, balanced 32")


def http(show_rounds):
    groups = defaultdict(list)
    inputs = {}
    for r in records("events.csv"):
        run, idx = r["run"], int(r["id"])
        groups[run, int(r["rate"]), r["mode"], int(r["trial"])].append(r)
        affected = idx in range(4, 64, 8)
        if affected:
            assert int(r["input"]) == (355 if run == "tp-main" else 887)
        key = idx, (affected and run == "tp-main")
        assert inputs.setdefault(key, (r["input"], r["output"])) == (r["input"], r["output"])
    assert set(groups) == {(name, rate, mode, i) for name, modes in MODES.items()
                           for rate in (8, 48) for mode in modes for i in range(1, 5)}
    cells = {key: window(rows, key[1]) for key, rows in groups.items()}
    prefills(groups)
    assert sum(len(rows) for rows in groups.values()) == 5120
    print("SSE measurements: long-stream max gap P95, TTFT P95 (ms), goodput (req/s)")
    print("Run          RPS  mode                gap   first   goodput  passes  merged streams")
    for run, modes in MODES.items():
        for rate in (48, 8):
            for mode in modes:
                samples = [cells[run, rate, mode, i] for i in range(1, 5)]
                g, t, h = (median(s[key] for s in samples) for key in ("gap", "first", "goodput"))
                n = sum(s["passed"] for s in samples)
                m = sum(s["merged"] for s in samples)
                print(f"{run:12s} {rate:3}  {mode:15s} {g:8.2f} {t:8.2f} {h:7.3f} {n:4}/256 {m:6}")
                if show_rounds:
                    for i, s in enumerate(samples, 1):
                        print(f"  round {i}: gap={s['gap']:.3f} first={s['first']:.3f} "
                              f"goodput={s['goodput']:.4f} pass={s['passed']}/64")
                if run == "base2long" or mode == "native":
                    continue  # no pairing across independent servers
                ref = [cells[run, rate, "native", i] for i in range(1, 5)]
                print("  paired vs native, median [min,max]:", end="")
                for key in ("gap", "first", "goodput"):
                    ds = [s[key] - a[key] for s, a in zip(samples, ref)]
                    print(f" {key}={median(ds):+.3f} [{min(ds):+.3f},{max(ds):+.3f}]", end="")
                print()
    pairs, gaps = [], []
    for i in range(1, 5):
        a, b = (("tp-long", 48, mode, i) for mode in ("native", "balanced"))
        pairs.extend(zip(groups[a], groups[b]))
        assert cells[a]["long_gaps"].keys() == cells[b]["long_gaps"].keys()
        gaps += [cells[b]["long_gaps"][k] - v for k, v in cells[a]["long_gaps"].items()]
    assert sum(x["first_sha256"] == y["first_sha256"] for x, y in pairs) == 256
    assert sum(x["sequence_sha256"] == y["sequence_sha256"] for x, y in pairs) == 165
    assert len(gaps) == 64 and sum(g < 0 for g in gaps) == 62
    for mode, expected in [("native", 84.12), ("balanced", 49.49)]:
        ys = [cells["tp-long", 48, mode, i]["gap"] for i in range(1, 5)]
        assert round(median(ys), 2) == expected
    print("tp-long 48: first token matches 256/256, sequence matches 165/256, "
          f"shorter long gaps 62/64 (paired median {median(gaps):.2f} ms)")


def kernels():
    calls = defaultdict(list)
    for r in records("kernels.csv"):
        calls[r["route"], int(r["step"])].append(r)
    assert set(calls) == {(route, i) for route in ("auto", "nccl") for i in range(1, 5)}
    for route in ("auto", "nccl"):
        begins, ends = [], []
        for i in range(1, 5):
            rows = calls[route, i]
            assert [int(r["call"]) for r in rows] == list(range(1, 75))
            assert [r["op"] for r in rows] == ["AR"] * 73 + ["AG"]
            for r in rows[:-1]:
                a, b = float(r["r0_start_us"]), float(r["r1_start_us"])
                da, db = float(r["r0_duration_us"]), float(r["r1_duration_us"])
                assert min(da, db) > 0
                begins.append(abs(a - b))
                ends.append(abs((a + da) - (b + db)))
        assert len(begins) == 292 and median(ends) < 1
        assert round(median(begins)) == (217 if route == "auto" else 193)
        print(f"{route}: {len(begins)} AllReduce pairs; median absolute start/end difference "
              f"{median(begins):.3f}/{median(ends):.3f} us")


def decisions():
    obs = defaultdict(list)
    seen = set()
    for r in records("mixed.csv"):
        key = r["run"], r["case"], int(r["seq"])
        assert key not in seen
        seen.add(key)
        assert r["covered"] in {"0", "1"} and int(r["decodes"]) > 0
        mode = r["case"].split("-")[-1]
        assert mode in {"balanced", "balanced_comm"}
        args = (2048, int(r["decodes"]), float(r["gap_ms"]), float(r["age_ms"]),
                float(r["pending_ms"]), bool(int(r["covered"])))
        obs[r["run"]].append((mode, args, int(r["cap"]), int(r["tokens"]), float(r["cost_ms"])))
    assert {name: len(v) for name, v in obs.items()} == EXPECTED
    data = json.loads((HERE / "calibration.json").read_bytes())
    ar = data["all_reduce_us"]
    assert all(len(xs) == 8 for xs in ar.values())
    timings = {n: {"event_us": {"rounds": xs}} for n, xs in ar.items()}
    changed = 0
    for run, cases in obs.items():
        rows = [dict(case="profile", kind="step", tokens=int(n), work=[1], pending=0, total_ms=t)
                for n, times in data["step_ms"][run].items() for t in times]
        profile = fit(rows, 4, dict(all_reduce=timings))
        plain = Budget(profile, "balanced")
        guarded = Budget(profile, "balanced_comm")
        for mode, args, cap, tokens, cost in cases:
            a, b = plain.choose(*args), guarded.choose(*args)
            actual = a if mode == "balanced" else b
            assert 0 < tokens <= cap == actual.cap == 512
            assert math.isclose(cost, actual.expected_ms, abs_tol=1e-8)
            changed += a.cap != b.cap
        print(f"{run}: {len(cases)} mixed states; 512-token estimated cost "
              f"{plain.estimate(512)[0]:.2f} -> {guarded.estimate(512)[0]:.2f} ms")
    assert len(seen) == 9077 and changed == 0
    print(f"Changing only the AllReduce margin changed {changed}/{len(seen)} caps.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Verification requires assertions. Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", action="store_true", help="print per-round SSE statistics")
    http(parser.parse_args().rounds)
    kernels()
    decisions()
