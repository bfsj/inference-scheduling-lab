"""Rebuild the anonymous-trace serial simulation and compare the archived ledgers."""

import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.mooncake_trace import SOURCES, iter_requests, window_records, window_rows
from experiments.spill_trace_replay import PAGE_BYTES, run


def evidence(path):
    return sha256(path.read_bytes()).hexdigest()


def check(root):
    source = root/"trace"
    manifest = json.loads((source/"manifest.json").read_bytes())
    summaries = json.loads((root/"offline/summary.json").read_bytes())
    with TemporaryDirectory(prefix="mooncake-ledger-") as tmp:
        dest = Path(tmp)
        run(source, dest)
        rebuilt = json.loads((dest/"summary.json").read_bytes())
        for case, recorded in summaries.items():
            new = rebuilt.pop(case)
            name = case.split("-")[0]
            expected = recorded.copy()
            original = root/"offline"/f"{case}.csv.gz"
            if expected.pop("ledger_sha256") != evidence(original):
                raise ValueError(f"{case}: stored ledger changed")
            new.pop("ledger_sha256")
            if expected != new or new["trace_sha256"] != SOURCES[name]:
                raise ValueError(f"{case}: replay changed")
            with gzip.open(original,"rb") as a, gzip.open(dest/original.name,"rb") as b:
                if a.read() != b.read():
                    raise ValueError(f"{case}: per-request results differ")
            for count in new["arms"].values():
                if (count["stores"] != count["read_stores"]+count["unread_at_eviction"]+count["unread_at_end"]
                        or count["arrivals"] != count["completed"]+count.get("context_limit",0)+count.get("zero_length",0)
                        or count["unused_bytes"] != (count["stores"]-count["read_stores"])*PAGE_BYTES):
                    raise ValueError(f"{case}: page or request accounting mismatch")
        if rebuilt or len(summaries) != 6:
            raise ValueError("incomplete source/capacity grid")
    for name, info in manifest["data"].items():
        packed = source/info["compressed_file"]
        window = source/info["window_file"]
        if evidence(packed) != info["compressed_sha256"] or evidence(window) != info["window_sha256"]:
            raise ValueError(f"{name}: archived input changed")
        chosen = list(window_records(window_rows(iter_requests(packed))))
        # JSON normalization also converts the in-memory tuple of source IDs to a list.
        if json.loads(json.dumps(chosen)) != [json.loads(x) for x in window.read_bytes().splitlines()]:
            raise ValueError(f"{name}: the GPU window differs from the registered rule")
        with gzip.open(root/"offline"/f"{name}-window.csv.gz","rt",newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["arm"]=="all"]
        if [int(r["line"]) for r in rows] != [r["line_id"] for r in chosen]:
            raise ValueError(f"{name}: a frozen arrival was dropped")
    print("OK: pinned full traces, six row-by-row ledgers, frozen windows and byte balances")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    check(cli.parse_args().directory)
