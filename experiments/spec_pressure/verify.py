"""Offline replay of anonymous SSE intervals, or summarize six fresh loopback runs."""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import audit_steps
import tables
from decision import ARMS
from moon_input import load, materialize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"
TRACES = ("conversation", "toolagent")


def read_table(name):
    with (DATA / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def q95(xs):
    values = sorted(xs)
    return values[math.ceil(0.95 * len(values)) - 1]


def key(row):
    return row["scene"], row["arm"], row["rep"]


def compare(actual, stored):
    for field, value in actual.items():
        ref = stored[field]
        if value is None:
            assert ref == "", (field, value, ref)
        else:
            assert math.isclose(value, float(ref), abs_tol=1e-7, rel_tol=1e-10), (field, value, ref)


def archived():
    with gzip.open(DATA / "events.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def fresh(paths):
    """Read only completed runs. Check the physical device before pairing."""
    devices = set()
    for path in paths:
        assert (path / "finished.json").exists(), path
        lines = list(audit_steps.read(path / "monitor.jsonl"))
        assert lines[-1]["phase"] == "exit" and lines[-1]["rc"] == 0
        assert not any(c["outside"] for r in lines if r["phase"] == "run"
                       for c in r["cards"].values())
        for config in path.glob("*/config.json"):
            cfg = json.loads(config.read_bytes())
            devices.add(cfg["gpu"])
            assert len(devices) == 1
            if cfg["mode"] == "custom":
                audit_steps.audit(config.parent)
            for file in sorted(config.parent.glob("r[1-9]*-*.json")):
                rep, arm, scene = file.stem.split("-")
                for r in json.loads(file.read_bytes())["rows"]:
                    events = [[t, len(ids)] for t, ids in r["events"]]
                    yield scene, arm, rep, r["id"], r["lag"], r["e2e"], events


def replay(paths):
    inputs = load("cases.json")
    for trace in TRACES:
        inputs[trace] = materialize(trace)[0]
    plans = {scene: {str(r["id"]): r for r in reqs} for scene, reqs in inputs.items()}
    expected = {(scene, arm, f"r{i}") for scene in inputs
                for arm in (*ARMS, "base", "k2", *(() if scene in TRACES else ("k1","dyn")))
                for i in range(1, 3 if scene in TRACES else 5)}
    people = {}
    windows = {}
    if not paths:
        raw = read_table("requests")
        people = {(*key(r), r["id"]): r for r in raw}
        assert len(people) == len(raw) == 3698
        totals = read_table("windows")
        windows = {key(r): r for r in totals}
        assert len(totals) == 564 and set(windows) == expected
    groups = defaultdict(dict)
    for scene, arm, rep, rid, lag, latency, events in fresh(paths) if paths else archived():
        group = (scene, arm, rep)
        rid = str(rid)
        assert group in expected and rid not in groups[group]
        q = plans[scene][rid]
        n = sum(count for t, count in events)
        times = [t for t, count in events]
        assert all(count > 0 for t, count in events) and n == q["max_tokens"]
        assert times == sorted(times) and 0 < times[0] <= times[-1] <= latency
        gap = max((b-a for a,b in zip(times,times[1:])), default=0) if n>1 else None
        ttft = lag + times[0]
        r = dict(arrival_ms=q["ms"], prompt=len(q["token_ids"]), out=n, lag=lag, events=len(events),
                 e2e=lag+latency, ttft=ttft, maxgap=gap,
                 tpot=(times[-1]-times[0])/(n-1) if n>1 else None,
                 passed=int(ttft <= 250 and (gap or 0) <= 100))
        if not paths:
            compare(r, people.pop((*group, rid)))
        groups[group][rid] = r
    assert not people and set(groups) == expected
    rows = []
    for group in sorted(groups):
        scene, arm, rep = group
        assert groups[group].keys() == plans[scene].keys()
        batch = list(groups[group].values())
        insert = scene in ("insert4", "newlong")
        focus = [r for r in batch if not r["arrival_ms"]] if insert else batch
        extra = None
        if insert:
            newcomer, = [r for r in batch if r["arrival_ms"]]
            extra = newcomer["ttft"]
        def tail(field):
            return q95(r[field] for r in focus if r[field] is not None)
        seconds = max(r["arrival_ms"] + r["e2e"] for r in batch) / 1000
        count = sum(r["out"] for r in batch)
        passed = sum(r["passed"] for r in batch)
        lag = [r["lag"] for r in batch]
        w = dict(n=len(batch), out=count, prompt=sum(r["prompt"] for r in batch),
                 seconds=seconds, tps=count/seconds, passed=passed, goodput=passed/seconds,
                 ttft_p95=tail("ttft"), tpot_p95=tail("tpot"), gap_p95=tail("maxgap"),
                 over1s=sum((r["maxgap"] or 0)>1000 for r in focus), extra_ttft=extra,
                 lag_max=max(lag), timely=int(max(lag)<=50 and q95(lag)<=10))
        if not paths:
            saved = windows[group]
            compare(w, saved)
            for k in ("steps","skipped","empty_limit","preempted","extra_pre","draft","accept"):
                w[k] = int(saved[k]) if saved[k] else None
        rows.append(dict(scene=scene,arm=arm,rep=rep,**w))
    return rows


def contrasts(rows):
    by_key = {key(w):w for w in rows}
    pairs = defaultdict(list)
    for a in rows:
        scene, arm, rep = key(a)
        for ref in tables.ARMS:
            b = by_key.get((scene,ref,rep))
            if not b or arm == ref:
                continue
            diff = dict(delta_pct=100*(a["tps"]/b["tps"]-1))
            for k in ("ttft_p95","gap_p95","extra_ttft"):
                if a[k] is not None:
                    diff["d_"+k] = a[k]-b[k]
            pairs[scene,arm,ref].append(diff)
    result = []
    for (scene,arm,ref), group in pairs.items():
        row = dict(scene=scene,arm=arm,reference=ref)
        for k in group[0]:
            values = [d[k] for d in group]
            row.update({k:median(values), k+"_lo":min(values), k+"_hi":max(values)})
        result.append(row)
    return result


def audit_summary(rows):
    index = {key(r):r for r in rows}
    monitor = read_table("monitor")
    marked = {tuple(m["label"].split("/")[-1].split("-")) for m in monitor}
    assert len(monitor) == len(index) and marked == {(rep,a,s) for s,a,rep in index}
    assert all(int(m["valid"]) and min(int(m["nvml"]),int(m["host"])) > 0 for m in monitor)
    assert sum(r["steps"] or 0 for r in rows) == 106476
    assert sum(r["empty_limit"] or 0 for r in rows if r["arm"]=="guard") == 8567
    assert not any(r["empty_limit"] for r in rows if r["arm"] in ("split","both"))
    mechanism = read_table("mechanism")
    assert len(mechanism) == 28
    for r in mechanism:
        w = index[key(r)]
        assert w["skipped"] == int(r["skip_while_over"]) + int(r["skip_after_pressure"])
        assert w["preempted"] == int(r["repeated_preemptions"]) + int(r["unique_preempted"])
        assert w["steps"] == int(r["steps"]) and w["extra_pre"] == int(r["extra_pre"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", help="new completed GPU run folders")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O: consistency checks use assertions")
    rows = replay(args.runs)
    effects = contrasts(rows)
    if not args.runs:
        audit_summary(rows)
        with TemporaryDirectory() as tmp:
            tables.build(Path(tmp), rows, effects)
            assert (Path(tmp)/"tables.md").read_text(encoding="utf8") == (DATA/"tables.md").read_text(encoding="utf8")
    print(len(rows), "windows,", sum(r["n"] for r in rows), "requests,", sum(r["out"] for r in rows), "tokens")
    for e in effects:
        if e["scene"] in TRACES and e["arm"] == "gate" and e["reference"] in ("base","k2","adapt"):
            print(e["scene"], "gate vs", e["reference"], "%+.2f%%" % e["delta_pct"])
