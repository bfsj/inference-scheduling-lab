"""Summarize admission and interruptions. Never score or reconstruct idle gaps from waiting samples."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path

from slo_report import lines


def examine(root):
    rows = lines(root,"monitor.jsonl")
    by = defaultdict(list)
    for row in rows:
        by[row["phase"]].append(row)
    header = by["config"][0]
    begin = header["t"]
    finish = rows[-1]["t"]
    when = datetime.fromtimestamp(begin,timezone.utc).isoformat(timespec="seconds")
    gpu = None
    attempts = dict(run=root.name,utc=when,wall_s=round(finish-begin,3),
                    candidates=header["args"]["groups"],last_phase=rows[-1]["phase"])
    # Waiting snapshots are sparse: they cannot demonstrate 15 continuous
    # idle seconds. The denser preflight is stored only on admission.
    snapshots = by["waiting"]
    free = Counter()
    qualified = 0
    for row in snapshots:
        clear = sorted(int(i) for i,c in row["cards"].items()
                       if not c["pid_bytes"] and not c["gpu"] and c["used"] < 2**30)
        free[",".join(map(str,clear)) or "none"] += 1
        qualified += int(any(set(group).issubset(clear) for group in attempts["candidates"]))
    attempts.update(waiting_snapshots=len(snapshots),free_at_snapshot=dict(free),
                    snapshots_with_any_candidate=qualified)
    if not by["launch"]:
        return attempts
    launch = by["launch"][0]
    gpu = launch["group"]
    observations = by["run"]
    conflicts = [r for r in observations if any(c["outside"] for c in r["cards"].values())]
    active = [r for r in observations if any(set(map(int,c["pid_bytes"]))-set(c["outside"])
                                                for c in r["cards"].values())]
    clean_end = (conflicts[0] if conflicts else rows[-1])["t"]
    baseline = by["baseline"]
    attempts.update(group=gpu,baseline_s=round(baseline[-1]["mono"]-baseline[0]["mono"],3),
                    observed_to_conflict_or_end_s=round(clean_end-launch["t"],3),
                    owned_process_samples=len(active),observed_conflicts=len(conflicts),
                    first_conflict_utc=(datetime.fromtimestamp(clean_end,timezone.utc).isoformat(
                        timespec="milliseconds") if conflicts else None),
                    reason=rows[-1].get("reason"),rc=rows[-1].get("rc"),
                    cells=sum(1 for f in root.glob("r[0-9]*.json*") if ".warm." not in f.name))
    return attempts


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a = p.parse_args()
    roots = sorted({f.parent for f in a.root.rglob("monitor.jsonl*")})
    for root in roots:
        print(json.dumps(examine(root)))
