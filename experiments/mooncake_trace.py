"""Map the pinned Mooncake FAST'25 traces to deterministic Qwen-compatible token IDs."""

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import struct
from urllib.request import Request, urlopen


REVISION = "8cdb4290380e2854cbb73b49fa0fccfcde93d497"
BASE = f"https://raw.githubusercontent.com/kvcache-ai/Mooncake/{REVISION}/FAST25-release/traces"
SOURCES = {
    "conversation": "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df",
    "toolagent": "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
}
GPU_CONTEXT = 40960
BLOCK = 512
PAGE = 256
ZERO = bytes(16)


@dataclass(frozen=True)
class TraceRequest:
    dataset: str
    line_id: int
    timestamp_ms: int
    input_length: int
    output_length: int
    hash_ids: tuple

    @classmethod
    def from_window(cls, row):
        return cls(row["dataset"], row["line_id"], row["timestamp_ms"],
                   row["input_length"], row["output_length"], tuple(row["hash_ids"]))

    def _symbols(self, length):
        # Public IDs are scoped to each workload. Only complete source blocks
        # justify sharing. A partial source block stays request-private.
        dataset_id = 1 if self.dataset == "conversation" else 2
        for page in range((length + PAGE - 1) // PAGE):
            index, half = divmod(page, 2)
            complete = (index + 1) * BLOCK <= self.input_length
            identity = self.hash_ids[index] if complete else self.line_id
            yield struct.pack(">BBBQ", dataset_id, int(complete), half, identity)

    def page_keys(self, include_last_full=False, limit=None):
        """Chained keys for reusable pages, or all complete prompt pages after prefill."""
        length = self.input_length if limit is None else min(self.input_length, max(0, limit))
        size = max(0, length - (not include_last_full)) // PAGE * PAGE
        keys = []
        previous = ZERO
        for symbol in self._symbols(size):
            previous = hashlib.blake2b(previous + symbol, digest_size=16).digest()
            keys.append(previous)
        return tuple(keys)

    def tokens(self, limit=None):
        """Page headers make different source identities distinguishable in each half."""
        length = self.input_length if limit is None else min(self.input_length, max(0, limit))
        result = []
        for symbol in self._symbols(length):
            # Use SHAKE only for synthetic token variation. The complete identity
            # header already distinguishes pages, independent of hash collisions.
            data = symbol + hashlib.shake_256(symbol).digest(PAGE - len(symbol))
            result.extend(1000 + byte for byte in data)
        return result[:length]

    def output_tokens(self, limit=None):
        length = self.output_length if limit is None else min(self.output_length, max(0, limit))
        # Each generated token carries a request-specific ID. All published files
        # fit this disjoint ordinary-vocabulary range (the highest line is 23608).
        token = 65536 + 2 * self.line_id + (self.dataset == "toolagent")
        if token >= 150000:
            raise ValueError("request ID outside reserved deterministic output range")
        return [token] * length

    @property
    def runnable(self):
        return (self.input_length > 0 and self.output_length > 0
                and self.input_length + self.output_length <= GPU_CONTEXT)


def iter_requests(path, dataset=None):
    """Read in chronological order, keep the one-based source line as request ID."""
    path = Path(path)
    dataset = dataset or path.name.split("_", 1)[0]
    if dataset not in SOURCES:
        raise ValueError(f"unknown trace {dataset}")
    opener = gzip.open if path.suffix == ".gz" else open
    last = -1
    with opener(path, "rb") as stream:
        for line_id, line in enumerate(stream, 1):
            row = json.loads(line)
            t, n, m, ids = (row[k] for k in ("timestamp", "input_length", "output_length", "hash_ids"))
            if (any(type(x) is not int or x < 0 for x in (t,n,m)) or t < last
                    or len(ids) != (n + BLOCK - 1) // BLOCK
                    or any(type(x) is not int or not 0 <= x < 2**64 for x in ids)):
                raise ValueError(f"invalid source fields at {dataset}:{line_id}")
            yield TraceRequest(dataset, line_id, t, n, m, tuple(ids))
            last = t


def window_rows(requests, target=32):
    cut = None
    result = []
    for row in requests:
        if cut is not None and row.timestamp_ms > cut:
            break
        result.append(row)
        if len(result) == target:
            cut = row.timestamp_ms
    return result


class KnownAccess:
    """Labels independent of device cache and route choice; no simulated residency."""
    def __init__(self):
        self.last_seen = {}

    def measure(self, req):
        pages = req.page_keys()
        # The trace establishes only shared complete 512-token source blocks.
        # Use their corresponding pages, capped by the engine's last-page rule.
        count = 0
        for key in pages[:2*(req.input_length//BLOCK)]:
            if key not in self.last_seen:
                break
            count += 1
        gap = req.timestamp_ms - self.last_seen[pages[count-1]] if count else None
        return count, gap

    def observe(self, req):
        keys = req.page_keys(include_last_full=True)
        for key in keys[:2*(req.input_length//BLOCK)]:
            self.last_seen[key] = req.timestamp_ms


def window_records(window):
    all_seen, admitted = KnownAccess(), KnownAccess()
    for req in window:
        count, gap = all_seen.measure(req)
        eligible, eligible_gap = admitted.measure(req)
        yield dict(dataset=req.dataset, line_id=req.line_id, timestamp_ms=req.timestamp_ms,
                   arrival_ms=req.timestamp_ms-window[0].timestamp_ms, input_length=req.input_length,
                   output_length=req.output_length, hash_ids=req.hash_ids, runnable=req.runnable,
                   known_prefix_pages=count, known_prefix_gap_ms=gap,
                   runnable_known_prefix_pages=eligible, runnable_known_prefix_gap_ms=eligible_gap)
        all_seen.observe(req)
        if req.runnable:
            admitted.observe(req)


def coverage(rows):
    admitted = [r for r in rows if r["runnable"]]
    def totals(items, key):
        return dict(requests=len(items), input_tokens=sum(i["input_length"] for i in items),
                    output_tokens=sum(i["output_length"] for i in items),
                    revisits=sum(i[key]>0 for i in items),
                    known_reused_tokens=PAGE*sum(i[key] for i in items))
    source = totals(rows, "known_prefix_pages")
    kept = totals(admitted, "runnable_known_prefix_pages")
    return dict(start_timestamp_ms=rows[0]["timestamp_ms"], end_timestamp_ms=rows[-1]["timestamp_ms"],
                max_input=max(r["input_length"] for r in rows), max_output=max(r["output_length"] for r in rows),
                max_combined=max(r["input_length"]+r["output_length"] for r in rows),
                source=source, runnable=kept,
                retained_fraction={k:(kept[k]/v if v else None) for k,v in source.items()},
                outside_capacity=[r["line_id"] for r in rows if not r["runnable"]])


def audit_chains(requests):
    """Check a bijection to the upstream prefix trie while replaying all source arrivals.

    Each distinct raw 512-block edge has a private pair of 256-page identities.
    A second map enforces that equal converted prefixes never mean different raw edges.
    """
    nodes = {}
    owners = {}
    last_seen = {}
    gaps = []
    records = []
    reused_pages = 0
    for req in requests:
        node = 0
        keys = req.page_keys(include_last_full=True)
        reusable = max(0, req.input_length-1)//PAGE
        hit_count = 0
        last_hit_time = None
        for i, raw in enumerate(req.hash_ids[:req.input_length//BLOCK]):
            edge = (node,raw)
            node = nodes.setdefault(edge,len(nodes)+1)
            for half in (0,1):
                key = keys[2*i+half]
                raw_id = 2*node+half
                if owners.setdefault(key,raw_id) != raw_id:
                    raise ValueError("different raw prefixes have identical converted identities")
                seen = raw_id in last_seen
                if seen and 2*i+half < reusable:
                    if hit_count != 2*i+half:
                        raise ValueError("hole in previous raw observations")
                    hit_count += 1
                    last_hit_time = last_seen[raw_id]
                last_seen[raw_id] = req.timestamp_ms
        # The last observed occurrence may share the longest prefix accessed,
        # without having exactly the same total input or completing earlier.
        gap = None if not hit_count else req.timestamp_ms-last_hit_time
        if gap is not None:
            gaps.append(gap)
        reused_pages += hit_count
        records.append([req.line_id,req.timestamp_ms,hit_count,gap])
    if len(owners) != 2*len(nodes):
        raise ValueError("one raw full-block prefix maps to multiple page identities")
    return records, dict(unique_complete_source_prefixes=len(nodes),
                         unique_converted_shared_page_keys=len(owners),
                         known_reused_page_observations=reused_pages,
                         revisits=len(gaps), gap_ms_min=min(gaps,default=None),
                         gap_ms_median=median(gaps) if gaps else None,
                         gap_ms_max=max(gaps,default=None))


def pack_source(raw, dest):
    with dest.open("wb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", compresslevel=9, mtime=0) as zipped:
            zipped.write(raw)


def prepare(dest, cache=None):
    dest.mkdir(exist_ok=True, parents=True)
    report = dict(commit=REVISION, source_block_tokens=BLOCK, engine_page_tokens=PAGE,
                  gpu_context=GPU_CONTEXT, data={})
    for name, expected in SOURCES.items():
        filename = f"{name}_trace.jsonl"
        if cache is None:
            with urlopen(Request(f"{BASE}/{filename}", headers={"User-Agent":"kv-admission-lab"}), timeout=60) as response:
                raw = response.read()
        else:
            raw = (cache/filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"upstream digest mismatch: {filename}")
        compressed = dest/(filename + ".gz")
        pack_source(raw, compressed)
        rows = list(iter_requests(compressed))
        selected = list(window_records(window_rows(rows)))
        visits, stats = audit_chains(rows)
        visits_file = dest/f"{name}-reuse.jsonl.gz"
        pack_source(b"".join((json.dumps(v,separators=(",", ":"))+"\n").encode() for v in visits),
                    visits_file)
        window_file = dest/f"{name}-window.jsonl"
        window_file.write_bytes(b"".join((json.dumps(r, separators=(",", ":"))+"\n").encode()
                                         for r in selected))
        report["data"][name] = dict(
            url=f"{BASE}/{filename}", source_sha256=expected, source_bytes=len(raw),
            compressed_file=compressed.name, compressed_sha256=hashlib.sha256(compressed.read_bytes()).hexdigest(),
            requests=len(rows), start_ms=rows[0].timestamp_ms, end_ms=rows[-1].timestamp_ms,
            input_tokens=sum(r.input_length for r in rows), output_tokens=sum(r.output_length for r in rows),
            reuse_file=visits_file.name, reuse_sha256=hashlib.sha256(visits_file.read_bytes()).hexdigest(),
            source_reuse=stats,
            window_file=window_file.name, window_sha256=hashlib.sha256(window_file.read_bytes()).hexdigest(),
            window=coverage(selected))
    (dest/"manifest.json").write_bytes((json.dumps(report,indent=2)+"\n").encode())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Directory containing original upstream JSONL files")
    args = parser.parse_args()
    prepare(args.out, args.cache)
