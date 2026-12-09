"""Compare the model's actual next-token decisions before each scripted token is fed."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path


ARMS = ("off", "all", "selective")
RESTORES = ("neither", "left_only", "right_only", "both")


def require(value, message):
    if not value:
        raise ValueError(message)


def load_arm(path, identity, env, accepted):
    compressed = path.read_bytes()
    d = json.loads(gzip.decompress(compressed))
    require((d["pages"], d["trial"], d["arm"]) == identity and d["dataset"] == env["dataset"]
            and d["trace_sha256"] == env["trace_sha256"], f"wrong case: {path}")
    stats = d["stats"]
    require(stats["forced_outputs"] and stats["router"] == "work", f"wrong history or router: {path}")
    receipts = Counter()
    for lane_id, lane in enumerate(stats["transfer_events_by_replica"]):
        for e in lane:
            if e["direction"] == "H2D":
                receipts[lane_id, e["rid"]] += 1
    rows = d["rows"]
    require([r["id"] for r in rows] == accepted, "different request order or accepted population")
    for r in rows:
        ids = r["model_argmax_ids"]
        require(len(ids) == r["generated"] > 0 and all(type(x) is int and x >= 0 for x in ids),
                f"invalid observed token decisions: {path}, rid={r['id']}")
        reads = receipts.pop((r["lane"], r["id"]), 0)
        require(reads == sum(x["cpu_hit_pages"] for x in r["admissions"]), "worker receipt mismatch")
        if identity[-1] == "off":
            require(reads == 0, "CPU-off arm restored a page")
        r["actual_h2d_pages"] = reads
    require(not receipts, f"unattributed restore: {path}")
    return rows, sha256(compressed).hexdigest()


def empty():
    return dict(requests=0, exact_requests=0, positions=0, equal_positions=0,
                different_replica_assignments=0, first_difference=None)


def compare(left_rows, right_rows):
    groups = {k: empty() for k in ("overall", *RESTORES)}
    for left, right in zip(left_rows, right_rows, strict=True):
        require(all(left[k] == right[k] for k in ("id", "arrival_ms", "generated", "input_tokens", "cohort")),
                "different request or output budget")
        a, b = left["model_argmax_ids"], right["model_argmax_ids"]
        left_h2d, right_h2d = left["actual_h2d_pages"], right["actual_h2d_pages"]
        name = RESTORES[int(bool(left_h2d)) + 2*int(bool(right_h2d))]
        equal = sum(x == y for x, y in zip(a, b, strict=True))
        for k in ("overall", name):
            g = groups[k]
            g["requests"] += 1
            g["positions"] += len(a)
            g["equal_positions"] += equal
            g["exact_requests"] += equal == len(a)
            g["different_replica_assignments"] += left["lane"] != right["lane"]
            if equal != len(a) and g["first_difference"] is None:
                i = next(i for i in range(len(a)) if a[i] != b[i])
                g["first_difference"] = dict(rid=left["id"], step_1based=i+1, left_id=a[i], right_id=b[i],
                                             left_h2d_pages=left_h2d, right_h2d_pages=right_h2d,
                                             left_lane=left["lane"], right_lane=right["lane"])
    return groups


def audit(window):
    require((window/"OK").read_text().strip() == "completed", "no completed GPU window")
    runs = window/"runs"
    env = json.loads((runs/"environment.json").read_bytes())
    arrivals = json.loads((runs/"arrivals.json").read_bytes())
    accepted = [a["id"] for a in arrivals if a["accepted"]]
    require(len(accepted) == len(set(accepted)), "duplicate request IDs")
    rounds, digests = [], {}
    for pages in env["gpu_pages"]:
        for trial in range(1, len(env["round_orders"]) + 1):
            loaded = {}
            for arm in ARMS:
                name = f"{pages}-{trial}-{arm}.json.gz"
                loaded[arm], digests[name] = load_arm(runs/name, (pages, trial, arm), env, accepted)
            for left, right in (("off", "all"), ("all", "selective")):
                groups = compare(loaded[left], loaded[right])
                rounds.append(dict(pages=pages, trial=trial, left=left, right=right, groups=groups))
    require(set(digests) == {p.name for p in runs.glob("*.json.gz")}, "unexpected or missing arms")
    return dict(dataset=env["dataset"], trace_sha256=env["trace_sha256"], accepted_per_arm=len(accepted),
                raw_sha256=digests, rounds=rounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", type=Path, nargs="+")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for window in args.window:
        summary = audit(window)
        path = window/"argmax-audit.json"
        if args.write:
            path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        else:
            require(summary == json.loads(path.read_bytes()), f"archived summary changed: {path}")
        print(f"{summary['dataset']}: {len(summary['rounds'])} paired comparisons verified")


if __name__ == "__main__":
    main()
