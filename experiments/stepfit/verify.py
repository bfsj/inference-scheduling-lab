"""Recalculate single-GPU step counts, SSE latencies and output agreement."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import math
from pathlib import Path
import re
from statistics import median

ARCHIVE = Path(__file__).resolve().parent / "data"
MODES = ("native", "mixed512", "balanced", "stepfit")
RATES, ROUNDS = (8, 48), range(1, 5)
LENGTHS = dict(zip(range(4, 64, 8), (551, 635, 887, 551, 635, 551, 887, 551)))


def check(condition, context):
    if not condition:
        raise ValueError(context)


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(.95 * len(ordered)) - 1]


def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def case(row):
    trial, rate, mode = row["case"].split("-")
    return (int(rate), int(trial.removeprefix("r")), mode), int(row["id"])


def load(folder):
    chunks, cells = defaultdict(list), defaultdict(dict)
    for part in read(folder / "prefill.csv"):
        chunks[case(part)].append(part)
    for row in read(folder / "requests.csv"):
        key, i = case(row)
        context = f"{row['case']} id={i}"
        check(i not in cells[key], context + ": duplicate")
        parts = chunks.pop((key, i))
        remain = int(row["prompt"]) - int(row["reused"])
        prev, finish = -1, False
        for j, part in enumerate(parts):
            n, seq, cap = (int(part[k]) for k in ("assigned", "seq", "cap"))
            check(seq > prev and 0 < n <= min(cap, remain), context + ": invalid allocation")
            check(int(part["first_token"]) == int(j == len(parts)-1), context + ": first token")
            if part["front"] == "1" and part["remaining"]:
                check(remain == int(part["remaining"]), context + ": remaining work")
            if part["reason"] == "finish" and part["front"] == "1":
                check(key[2] == "stepfit" and int(part["grid"]) == 512 and
                      512 < cap <= 960 and cap == int(part["decodes"]) + n and
                      remain == n and 0 < float(part["expected_ms"]) <= float(part["window_ms"]),
                      context + ": invalid finish decision")
                finish = True
            remain -= n
            prev = seq
        check(remain == 0, context + ": prompt accounting")
        times = [float(x) for x in row["sse_ms"].split("|")]
        check(2 <= len(times) <= int(row["output"]) and times == sorted(times) and
              all(math.isfinite(t) and t >= 0 for t in times), context + ": SSE timestamps")
        check(0 <= float(row["start_ms"]) < float(row["end_ms"]) and
              all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("first_sha256", "output_sha256")),
              context + ": duration or hash")
        cells[key][i] = dict(
            prompt=int(row["prompt"]), output=int(row["output"]), reused=int(row["reused"]),
            chunks=tuple(int(x["assigned"]) for x in parts), finish=finish,
            first=row["first_sha256"], sequence=row["output_sha256"],
            ttft=times[0], gap=max(b-a for a, b in zip(times, times[1:])),
            lag=float(row["lag_ms"]), start=float(row["start_ms"]), end=float(row["end_ms"]))

    check(not chunks and set(cells) == set(product(RATES, ROUNDS, MODES)), "incomplete design")
    for key, rows in cells.items():
        check(set(rows) == set(range(64)), f"{key}: missing request")
        check(all(rows[i]["prompt"] == n for i, n in LENGTHS.items()), f"{key}: input lengths")
        check(sorted(r["output"] for r in rows.values()) == [8]*48+[128]*16, f"{key}: output budgets")
        lags = [r["lag"] for r in rows.values()]
        check(p95(lags) <= 10 and max(lags) <= 50, f"{key}: late arrivals")
        planned = [row["start"] - row["lag"] - i * 1000 / key[0] for i, row in rows.items()]
        check(max(planned) - min(planned) < 5, f"{key}: inconsistent arrival times")
        for i, row in rows.items():
            ref = cells[8, 1, "native"][i]
            check((row["prompt"], row["output"]) == (ref["prompt"], ref["output"]),
                  f"{key} id={i}: changed workload")
    return cells


def report(cells, *, archived=False):
    print("SSE: per-run p95 then median across rounds; goodput uses measured wall time")
    print("rate  mode       TTFT_ms  long_peak_ms   goodput/s    passed")
    for rate, mode in product(RATES, MODES):
        stats = []
        for rnd in ROUNDS:
            rows = cells[rate, rnd, mode].values()
            elapsed = (max(r["end"] for r in rows) - min(r["start"] for r in rows)) / 1000
            passed = sum(r["ttft"] <= 250 and r["gap"] <= 100 for r in rows)
            stats.append((p95(r["ttft"] for r in rows),
                          p95(r["gap"] for r in rows if r["output"] == 128),
                          passed / elapsed, passed))
        ttft, gap, goodput, passed = zip(*stats)
        print(f"{rate:4}  {mode:10} {median(ttft):7.2f} {median(gap):13.2f} "
              f"{median(goodput):11.3f}  {sum(passed):4}/256")
    print("\nstepfit minus baseline for matched 551-token inputs, TTFT in ms")
    print("rate  baseline   2->1   per-round count   paired median [min, max]")
    for baseline in MODES[:-1]:
        pairs, total = [], 0
        for rate in RATES:
            deltas, saved = [], []
            for rnd in ROUNDS:
                group = [(cells[rate, rnd, baseline][i], cells[rate, rnd, "stepfit"][i])
                         for i in range(64)]
                pairs.extend(group)
                target = [(a, b) for a, b in group if a["prompt"] == 551]
                check(len(target) == 4, "target stratum")
                saved.append(sum(len(a["chunks"]) == 2 and len(b["chunks"]) == 1 for a, b in target))
                deltas.append(median(b["ttft"] - a["ttft"] for a, b in target))
            total += sum(saved)
            if archived:
                expected = 0 if baseline == "native" else {8: 16, 48: 12}[rate]
                check(sum(saved) == expected, f"archived step counts changed: {baseline} at {rate}")
            print(f"{rate:4}  {baseline:10} {sum(saved):2}/16   {saved!s:16} "
                  f"{median(deltas):+6.2f} [{min(deltas):+.2f}, {max(deltas):+.2f}]")
        first, whole, cache = [sum(a[k] == b[k] for a, b in pairs) for k in ("first", "sequence", "reused")]
        print(f"  both rates: {total}/32 two steps -> one")
        if archived:
            matches = {"native": 405, "mixed512": 399, "balanced": 400}
            check(first == cache == 512 and whole == matches[baseline], "archived output or cache agreement")
        print(f"  matching first token {first}/512, sequence {whole}/512, cache count {cache}/512")
        for length in (551, 635, 887):
            cohort = [(a, b) for a, b in pairs if a["prompt"] == length]
            one = [sum(len(t[j]["chunks"]) == 1 for t in cohort) for j in (0, 1)]
            finishes = sum(b["finish"] for _, b in cohort)
            print(f"  {length} tokens, n={len(cohort)}: single step {one[0]} -> {one[1]}, "
                  f"exact finish decisions {finishes}")
    for i in (4, 44):
        sample = [cells[48, 1, m][i] for m in MODES]
        print(f"\n48/s round 1 id={i}")
        for mode, row in zip(MODES, sample):
            print(f"  {mode:10} parts={row['chunks']} TTFT={row['ttft']:.2f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=ARCHIVE)
    path = parser.parse_args().data.resolve()
    report(load(path), archived=path == ARCHIVE)
