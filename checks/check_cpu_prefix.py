"""Recalculate the single-replica comparison from per-step and per-transfer records."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def distribution(values):
    return dict(min=min(values), median=median(values), max=max(values))


def check(root, rounds=6):
    manifest = root.parent/"remote-sha256.txt"
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf8").splitlines():
            expected, name = line.split(maxsplit=1)
            parent = root.parent
            if name.startswith(("data01/", "window01/")) and not (parent/name).is_file():
                parent = parent/"interrupted-01"
            assert sha256((parent/name).read_bytes()).hexdigest() == expected, name
    audit = rows(root/"audit.jsonl")
    cases = rows(root/"rounds.jsonl")
    groups = {}
    byte_count = 36*1024**2
    teachers = {c["prefix_pages"]: c["revisit"]["observed"] for c in audit if c["mode"] == "hot"}
    assert len(audit) == 9 and set(teachers) == {1, 2, 3}
    for case in audit + cases:
        n, mode, result = case["prefix_pages"], case["mode"], case["revisit"]
        assert len(result["steps"]) == len(result["observed"]) == 4
        assert result["supplied"] == teachers[n]
        assert (case["free_pages"],case["pinned_pages"]) == (4,0)
        assert len(result["steps"][0]["cached_pages"]) == (0 if mode=="recompute" else n)
        assert (result["gpu_hits"],result["cpu_hits"]) == {
            "recompute": (0,0), "hot": (n,0), "cpu": (0,n)}[mode]
        if case["audit"] and mode == "cpu":
            assert len(case["original_sha256"]) == n
            assert case["original_sha256"] == case["final_sha256"]
        if mode == "cpu":
            events, saves = case["transfers"], {}
            copies = Counter()
            for event in events:
                ident = event["slot"], event["generation"], event["page_hash"]
                assert event["bytes"] == byte_count
                copies[event["direction"]] += 1
                if event["direction"] == "D2H":
                    assert ident not in saves
                    saves[ident] = 0
                else:
                    assert event["direction"] == "H2D" and ident in saves
                    saves[ident] += 1
            stats = case["cache"]
            assert stats["host_bytes"] == 3*byte_count and stats["staging_bytes"] == byte_count
            assert stats["d2h_bytes"] == copies["D2H"]*byte_count
            assert stats["h2d_bytes"] == copies["H2D"]*byte_count == n*byte_count
            assert stats["unused_stores"] == sum(v == 0 for v in saves.values())
        if not case["audit"]:
            key = (case["trial"], n)
            group = groups.setdefault(key, {})
            assert mode not in group
            group[mode] = case
    assert set(groups) == {(trial,n) for trial in range(1,rounds+1) for n in (1,2,3)}
    assert all(len(group) == 3 for group in groups.values())
    report = {}
    for n in (1,2,3):
        trials = [groups[key] for key in sorted(groups) if key[1] == n]
        assert trials
        metrics = {}
        for mode in ("hot","recompute","cpu"):
            arm = [g[mode] for g in trials]
            obs = [r["revisit"] for r in arm]
            metrics[mode] = dict(ttft_ms=distribution([r["ttft_ms"] for r in obs]),
                                 model_prefill_rpc_ms=distribution([r["steps"][0]["model_rpc_ms"] for r in obs]),
                                 prime_to_last_output_ms=distribution([r["elapsed_ms"] for r in arm]),
                                 model_argmax_four_exact=sum(r["observed"] == teachers[n] for r in obs),
                                 trials=len(obs))
            if mode != "hot":
                metrics[mode]["pressure_ttft_ms"] = distribution([r["pressure"]["ttft_ms"] for r in arm])
            if mode == "cpu":
                for direction in ("D2H","H2D"):
                    for field in ("copy_ms","layout_ms","rpc_ms","bytes"):
                        values = [sum(e[field] for e in r["transfers"] if e["direction"]==direction) for r in arm]
                        metrics[mode][direction+"_"+field] = distribution(values)
                metrics[mode]["unused_stores_per_trial"] = distribution([r["cache"]["unused_stores"] for r in arm])
        for lhs,rhs in (("recompute","cpu"),("recompute","hot"),("cpu","hot")):
            values = [g[lhs]["revisit"]["ttft_ms"]-g[rhs]["revisit"]["ttft_ms"] for g in trials]
            metrics[lhs+"_minus_"+rhs+"_ttft_ms"] = distribution(values)
        metrics["recompute_minus_cpu_whole_trace_ms"] = distribution([
            g["recompute"]["elapsed_ms"] - g["cpu"]["elapsed_ms"] for g in trials])
        report[n] = metrics
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.rounds), indent=2, allow_nan=False))
