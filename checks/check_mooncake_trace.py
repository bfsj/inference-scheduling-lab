"""Rebuild the FAST'25 windows and prefix-identity evidence without network or GPU."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import struct
from zipfile import ZipFile

from experiments.mooncake_trace import (PAGE, REVISION, SOURCES, audit_chains, coverage,
                                        iter_requests, window_records, window_rows)


def verify_window_tokens(rows):
    # Independent token-level trie over all candidate pages in the actual GPU windows.
    # Paged nano-vLLM hashes token bytes with the preceding page's hash.
    physical = {}
    logical = {}
    for row in rows:
        seq = row.tokens()
        if len(seq) != row.input_length:
            raise ValueError("incomplete input")
        keys = row.page_keys(include_last_full=True)
        prev = b""
        for i, key in enumerate(keys):
            prev = sha256(prev + struct.pack("<256I", *seq[i*PAGE:(i+1)*PAGE])).digest()
            if physical.setdefault(prev,key) != key or logical.setdefault(key,prev) != prev:
                raise ValueError("token-level and symbolic prefix equivalence differ")
        if len(row.page_keys()) != (len(seq)-1)//PAGE:
            raise ValueError("last-page recompute convention differs")


def check(root):
    with ZipFile(root/"serial-sources.zip") as archive:
        for line in (root/"serial-source.sha256").read_text().splitlines():
            digest, path = line.split(maxsplit=1)
            data = archive.read(path) if path.endswith(".py") else (root/Path(path).name).read_bytes()
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"serial allocator study fingerprint changed: {path}")
    serial = {name:json.loads(rest) for name,rest in (
        line.split(maxsplit=1) for line in (root/"serial-cpu.log").read_text().splitlines())}
    if serial["hand"] != {"off":{"requests":5,"d2h":0,"h2d":0},"all":{"requests":5,"d2h":4,"h2d":2},
                          "selective":{"requests":5,"d2h":2,"h2d":2}}:
        raise ValueError("hand-checked two-page restore differs")
    manifest = json.loads((root/"manifest.json").read_bytes())
    if manifest["commit"] != REVISION or set(manifest["data"]) != set(SOURCES):
        raise ValueError("upstream identity differs")
    for dataset,expected in SOURCES.items():
        entry = manifest["data"][dataset]
        compressed = root/entry["compressed_file"]
        raw = gzip.decompress(compressed.read_bytes())
        if (sha256(raw).hexdigest() != expected or entry["source_sha256"] != expected
                or len(raw) != entry["source_bytes"]):
            raise ValueError(f"invalid original source: {dataset}")
        for kind in ("compressed", "reuse", "window"):
            if sha256((root/entry[f"{kind}_file"]).read_bytes()).hexdigest() != entry[f"{kind}_sha256"]:
                raise ValueError(f"{kind} file digest differs")
        rows = list(iter_requests(compressed))
        visits, stats = audit_chains(rows)
        archived = [json.loads(s) for s in gzip.decompress((root/entry["reuse_file"]).read_bytes()).splitlines()]
        if visits != archived or stats != entry["source_reuse"]:
            raise ValueError("full-source prefix provenance differs")
        frozen = window_rows(rows)
        records = list(window_records(frozen))
        window = [json.loads(s) for s in (root/entry["window_file"]).read_bytes().splitlines()]
        if json.loads(json.dumps(records)) != window or coverage(records) != entry["window"]:
            raise ValueError("window does not follow the frozen rule")
        if any([r["line_id"],r["timestamp_ms"],r["known_prefix_pages"],r["known_prefix_gap_ms"]] != v
               for r,v in zip(records,visits[:len(records)],strict=True)):
            raise ValueError("raw trie labels differ from window replayer")
        totals = (len(rows),rows[0].timestamp_ms,rows[-1].timestamp_ms,
                  sum(r.input_length for r in rows),sum(r.output_length for r in rows))
        if totals != tuple(entry[k] for k in ("requests","start_ms","end_ms","input_tokens","output_tokens")):
            raise ValueError("request coverage differs")
        if any(arm["requests"] != entry["window"]["runnable"]["requests"] for arm in serial[dataset].values()):
            raise ValueError("serial comparison did not include the entire eligible window")
        verify_window_tokens(frozen)
        print(f"OK {dataset}: {len(rows)} complete rows, {len(window)} frozen arrivals, "
              f"{stats['unique_complete_source_prefixes']} unique complete raw prefix edges")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    check(p.parse_args().directory)
