"""Audit trial-origin CPU hits, the rolling write allowance, and fixed-history argmax."""

import argparse
from collections import Counter, deque
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

from checks.check_spill_argmax import compare, load_arm, require


def identity(row):
    return (row["slot"], row["generation"], row["page_hash"])


def trial_origins(stats):
    first_reads, later_reads = Counter(), Counter()
    for lane, (actions, transfers, cache) in enumerate(zip(
            stats["spill_events_by_replica"], stats["transfer_events_by_replica"],
            stats["cpu_cache_by_replica"], strict=True)):
        stored, promoted, resident, seen_rids, evicted = set(), {}, set(), set(), set()
        recent_writes = deque()
        count = 0
        for action in actions:
            kind = action["action"]
            if kind == "admit":
                if action["new_logical_admission"]:
                    require(action["rid"] not in seen_rids, "duplicate logical admission")
                    seen_rids.add(action["rid"])
                    count += 1
                require(action["admitted_count"] == count, "admission clock mismatch")
            elif kind in ("trial_store","trial_promote","trial_evict"):
                require(action["admitted_count"] == count, "trial data saw a future admission")
                key = identity(action)
                if kind == "trial_store":
                    while recent_writes and count - recent_writes[0] >= 32:
                        recent_writes.popleft()
                    recent_writes.append(count)
                    require(key not in stored and len(recent_writes) <= 4, "trial write budget or identity")
                    stored.add(key)
                    resident.add(key)
                    require(len(resident) <= 4, "more than four unpromoted pages")
                elif kind == "trial_promote":
                    require(key in resident, "promotion did not resolve to live probationary page")
                    promoted[key] = action["rid"]
                    resident.remove(key)
                else:
                    require(key in resident, "evicted trial generation was not resident")
                    evicted.add(key)
                    resident.remove(key)
        written = set()
        reads = set()
        slots = {}
        for event in transfers:
            key = identity(event)
            if event["direction"] == "D2H":
                slots[event["slot"]] = key
                if key in stored:
                    written.add(key)
                continue
            require(event["direction"] == "H2D" and slots.get(event["slot"]) == key,
                    f"stale/missing H2D in lane {lane}")
            if key not in stored:
                continue
            if key not in reads:
                require(promoted.get(key) == event["rid"], "promotion lacks first matching worker H2D")
                first_reads[event["rid"]] += 1
            else:
                later_reads[event["rid"]] += 1
            reads.add(key)
        require(written == stored and reads == set(promoted), "worker and trial ledger differ")
        require((len(stored),len(reads),len(evicted),len(resident)) ==
                (cache["trial_stores"],cache["trial_promotions"],cache["trial_unused_evicted"],
                 cache["trial_unused_at_end"]), "trial lifetime categories do not reconcile")
    return first_reads, later_reads


def check_cpu_evidence(root):
    log = (root / "cpu-regression.log").read_bytes()
    require(log.rstrip().endswith(b"OK") and b"Ran 33 tests" in log, "incomplete CPU regression log")
    with (tarfile.open(root / "gpu" / "measured-sources.tar.gz") as gpu,
          ZipFile(root / "cpu-tests.zip") as tests):
        for line in (root / "cpu-source.sha256").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if name == "trial-policy.log":
                data = log
            elif name.startswith("tests/"):
                data = tests.read(name)
            else:
                data = gpu.extractfile(name).read()
            require(sha256(data).hexdigest() == digest, f"CPU source or evidence differs: {name}")
    for name in ("run.log", "run-pinned.log"):
        lines = (root / "http-cpu" / name).read_bytes().splitlines()
        require(b"OK" in lines and not any(b"skipped=" in line for line in lines), "HTTP test did not run")
        event = json.loads(lines[-1])
        require((event["completed"], event["cancelled"], event["active"]) == (4, 1, 0)
                and event["held_after_disconnect"] == [1, 1] and event["after_cancel"]["free"] == 2
                and event["after_cancel"]["pinned"] == 0, "HTTP page lifetime")
        copies = event["a_transfers"]
        require([e["direction"] for e in copies] == ["D2H", "H2D", "H2D"]
                and len({(e["epoch"], e["slot"], e["generation"]) for e in copies}) == 1
                and all(e["bytes"] == event["page_bytes"] for e in copies), "HTTP restored wrong identity")
        restores = event["restored_prefills"]
        require([(rid, tokens, pages) for rid, tokens, pages, digest in restores] == [(2, 256, 1), (4, 256, 1)]
                and all(before != after == restored[-1]
                        for (key, before, after), restored in zip(event["digest_before_after"], restores, strict=True)),
                "HTTP restored page content")


def audit(root):
    check_cpu_evidence(root)
    records = []
    for dataset, pages_list in (("tickets",(8,24)),("conversation",(160,))):
        runs = root/"gpu"/dataset/"runs"
        arrivals = json.loads((runs/"arrivals.json").read_bytes())
        env = json.loads((runs/"environment.json").read_bytes())
        accepted = [r["id"] for r in arrivals if r["accepted"]]
        revisits = {r["id"] for r in arrivals if r.get("turn")==1 and r.get("session") is not None}
        if dataset == "tickets":
            require(len(revisits) == 16 and 32 in revisits, "changed first-revisit cohort")
        for pages in pages_list:
            for trial in range(1,5):
                loaded = {}
                for arm in ("off","selective","all","trial"):
                    path = runs/f"{pages}-{trial}-{arm}.json.gz"
                    loaded[arm], _ = load_arm(path,(pages,trial,arm),env,accepted)
                raw = json.loads(gzip.decompress((runs/f"{pages}-{trial}-trial.json.gz").read_bytes()))
                first, later = trial_origins(raw["stats"])
                comparisons = {other: compare(loaded[other], loaded["trial"])
                               for other in ("off", "selective", "all")}
                groups = {other: result["overall"] for other, result in comparisons.items()}
                case = dict(dataset=dataset, pages=pages, trial=trial, argmax=groups,
                            selective_vs_trial_by_restore={k: v for k, v in comparisons["selective"].items()
                                                          if k != "overall"},
                            promoted_by_request=dict(sorted(first.items())),
                            later_restores_of_promoted_pages=dict(sorted(later.items())))
                if dataset == "tickets":
                    rows = []
                    for arm, requests in loaded.items():
                        for r in requests:
                            if r["id"] in revisits:
                                rows.append(dict(arm=arm,id=r["id"],lane=r["lane"],
                                            first_cpu=r["admissions"][0]["cpu_hit_pages"],
                                            first_gpu=r["admissions"][0]["gpu_hit_pages"],
                                            input_tokens=r["input_tokens"],prefill_tokens=r["prefill_tokens"],
                                            ttft_ms=r["ttft_ms"]))
                    case.update(first_revisit_promotions=sum(first[rid] for rid in revisits),
                                first_revisit_rows=rows)
                records.append(case)
    # JSON object keys are strings on disk.
    return json.loads(json.dumps(records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    data = audit(args.study)
    dest = args.study/"first-revisits.json"
    if args.write:
        dest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        require(data == json.loads(dest.read_bytes()), "first-revisit or actual argmax report differs")
    print("OK: trial slots and write budgets, all worker promotions, first revisits, and fixed-history argmax")
