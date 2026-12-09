"""Recompute the simultaneous four-arm trial-spill GPU comparison without CUDA."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

from checks.check_selective_gpu import PAGE_BYTES, check, dataset, metrics, read
from experiments.trial_study import ARMS, ORDERS


TRIAL_FIELDS = ("trial_stores", "trial_d2h_bytes", "trial_promotions",
                "trial_unused_evicted", "trial_unused_at_end", "trial_budget_skips",
                "trial_capacity_skips", "trial_ancestor_skips")
CONTRASTS = (("trial", "selective"), ("trial", "all"), ("trial", "off"),
             ("selective", "all"), ("selective", "off"), ("all", "off"))


def measure(row, requests, arrivals):
    result = metrics(row, requests, arrivals)
    stats = row["stats"]
    caches = stats["cpu_cache_by_replica"]
    for key in TRIAL_FIELDS:
        result[key] = sum(c.get(key,0) for c in caches)
    if row["arm"] == "trial":
        for cache, events in zip(caches,stats["spill_events_by_replica"],strict=True):
            check((cache["trial_capacity"],cache["trial_window"],cache["trial_write_limit"])
                  == (4,32,4), "unregistered trial parameters")
            check(cache["capacity"] == 32 and cache["trial_peak_resident"] <= 4,
                  "trial store exceeded shared capacity")
            store = [v for v in events if v["action"] == "trial_store"]
            promote = [v for v in events if v["action"] == "trial_promote"]
            check(len(store) == cache["trial_stores"] and len(promote) == cache["trial_promotions"]
                  and cache["trial_d2h_bytes"] == len(store)*PAGE_BYTES,
                  "trial store or promotion count disagrees with acknowledgements")
            check(cache["trial_unused_at_end"] + cache["trial_unused_evicted"] + len(promote) == len(store),
                  "trial generation fate ledger")
    else:
        check(result["trial_stores"] == result["trial_promotions"] == 0,
              "control arm used trial storage")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = args.directory
    windows = root.parents[1]/"selective-spill/trace"
    for line in (root/"raw.sha256").read_text().splitlines():
        expected,name = line.split(maxsplit=1)
        check(sha256((root/name).read_bytes()).hexdigest() == expected, f"remote fingerprint {name}")
    previous = root.parents[1]/"selective-spill/gpu"
    check((root/"model.sha256").read_text().splitlines() == (previous/"model.sha256").read_text().splitlines(),
          "different weights or model configuration")
    check(read(root/"nano-source.json") == read(previous/"nano-source.json"), "different backend")
    result = {}
    with tarfile.open(root/"measured-sources.tar.gz") as sources:
        for name in ("tickets","conversation"):
            folder = root/name
            env = read(folder/"runs/environment.json")
            check(env["arms"] == list(ARMS) and env["round_orders"] == list(map(list,ORDERS)),
                  "unexpected study design")
            original = read(previous/name/"runs/environment.json")
            check(all(env[k] == original[k] for k in (
                "trace_sha256","data_file_sha256","page_bytes","max_context","gpu_pages","cpu_pages",
                "chunk_budget","router","scheduler","ttft_target_ms","max_gap_target_ms","config_sha256")),
                  "mismatched previous study conditions")
            for path,digest in env["source_sha256"].items():
                check(sha256(sources.extractfile(path).read()).hexdigest() == digest,path)
            result[name] = dataset(folder,windows,arms=ARMS,orders=ORDERS,measure=measure,contrasts=CONTRASTS)
    output = root/"summary.json"
    if args.write:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        check(read(output) == result,"stale trial GPU summary")
    print("OK: 48 real-worker runs, two monitored windows, trial bytes and generation fates")


if __name__ == "__main__":
    main()
