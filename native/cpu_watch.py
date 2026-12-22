"""Sample only workers observed inside an already running window.py group.

Sidecar for Linux. The GPU guard owns admission, termination and timestamps.
Host telemetry is optional and cannot decide whether a run is valid.
"""
import argparse
import json
import os
from pathlib import Path
import time


def read_main(pid, group):
    try:
        if os.getpgid(pid) != group:
            return None
        path = Path("/proc") / str(pid)
        before = (path/"stat").read_text().rsplit(")",1)[1].split()
        runtime,queued,switches = map(int,(path/"schedstat").read_text().split())
        name = (path/"comm").read_text().strip()
        after = (path/"stat").read_text().rsplit(")",1)[1].split()
        # /proc/stat properties: pgrp=5, starttime=22, processor=39
        if before[19] != after[19] or int(after[2]) != group:
            return None
        return dict(pid=pid, task=name, created=after[19], cpu=int(after[36]),
                    runtime_ns=runtime, runqueue_ns=queued, slices=switches)
    except (OSError,ValueError,IndexError):
        return None


def main(root):
    with (root/"monitor.jsonl").open("rb") as monitor, (root/"host.jsonl").open("x") as out:
        group = None
        nodes = {n.name:(n/"cpulist").read_text().strip()
                 for n in Path("/sys/devices/system/node").glob("node[0-9]*")}
        def log(**fields):
            print(json.dumps(dict(t=time.time(),**fields)),file=out,flush=True)
        log(phase="start",nodes=nodes)
        last = time.monotonic()
        while time.monotonic()-last < 65:
            row = None
            while True:
                pos = monitor.tell()
                line = monitor.readline()
                if not line.endswith(b"\n"):
                    monitor.seek(pos)
                    break
                row = json.loads(line)
                last = time.monotonic()
                if row["phase"] == "launch":
                    group = row["pid"]
                    log(phase="attached",group=group)
                if row["phase"] in ("no_window","exit"):
                    log(phase="stop",reason=row["phase"])
                    return
            if group and row and row["phase"] == "run" and 0 <= time.time()-row["t"] < 1.5:
                pids = {int(pid) for c in row["cards"].values() for pid in c["pid_bytes"]
                        if int(pid) not in c["outside"]}
                records = [r for pid in sorted(pids) if (r:=read_main(pid,group))]
                if records:
                    log(phase="worker",source=row["t"],threads=records)
            time.sleep(.25)
        log(phase="lost_monitor")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    main(p.parse_args().root)
