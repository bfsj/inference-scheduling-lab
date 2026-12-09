"""Serial page ledger for the two public Mooncake traces. No latency model."""

import argparse
from collections import Counter, OrderedDict
import csv
import gzip
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path
from statistics import median

from engine.spill_policy import RecentPrefixes
from experiments.mooncake_trace import iter_requests, window_rows


PAGE = 256
PAGE_BYTES = 36 * 1024**2
ARMS = ("off", "all", "selective")


class Lane:
    """All requests finish serially. Physical GPU free slots retain their last key."""

    def __init__(self, slots, host_slots, arm, window):
        self.physical = [None] * slots
        self.free = OrderedDict.fromkeys(range(slots))
        self.gpu = {}
        self.host = OrderedDict()
        self.capacity = host_slots if arm != "off" else 0
        self.history = RecentPrefixes(window) if arm == "selective" else None
        self.counts = Counter()

    def recycle(self, protected):
        gid, _ = self.free.popitem(last=False)
        key = self.physical[gid]
        if key is None:
            return gid
        if self.gpu.get(key) == gid:
            del self.gpu[key]
        self.physical[gid] = None
        if self.capacity == 0 or key in self.host or key in protected:
            return gid
        victim = None
        if len(self.host) == self.capacity:
            victim = next((k for k in self.host if k not in protected), None)
            if victim is None:
                self.counts["protected_skips"] += 1
                return gid
        if self.history is not None:
            def available(ancestor):
                return ancestor in self.gpu or (ancestor in self.host and ancestor != victim)
            ok, reason = self.history.admit(key, available)
            if not ok:
                self.counts["skip_" + str(reason)] += 1
                return gid
        if victim is not None:
            reads = self.host.pop(victim)
            if not reads:
                self.counts["unread_at_eviction"] += 1
        self.host[key] = 0
        self.counts["stores"] += 1
        return gid

    def run(self, rid, length, output, keys):
        demand = (length - 1) // PAGE
        hits = []
        protected = set()
        for key in keys[:demand]:
            if key in self.gpu:
                gid = self.gpu[key]
                del self.free[gid]
            elif key in self.host:
                gid = None
                protected.add(key)
            else:
                break
            hits.append((key, gid))
        gpu_hits = len(hits) - len(protected)
        table = []
        for key, gid in hits:
            if gid is None:
                gid = self.recycle(protected)
                self.physical[gid] = key
                self.gpu[key] = gid
                if self.host[key] == 0:
                    self.counts["read_stores"] += 1
                self.host[key] += 1
                self.host.move_to_end(key)
                protected.remove(key)
            table.append(gid)
        prompt_pages = (length + PAGE - 1) // PAGE
        for _ in range(len(table), prompt_pages):
            table.append(self.recycle(protected))
        if self.history is not None:
            self.history.observe(rid, keys[:demand])
        for index in range(len(hits), len(keys)):
            gid = table[index]
            self.physical[gid] = keys[index]
            self.gpu[keys[index]] = gid
        total = length + output - 1
        for index in range(len(keys), (total + PAGE - 1) // PAGE):
            if index == len(table):
                table.append(self.recycle(protected))
            if (index + 1) * PAGE <= total:
                # Output token IDs use a separate request-private namespace.
                key = (rid, index)
                self.physical[table[index]] = key
                self.gpu[key] = table[index]
        for gid in reversed(table):
            self.free[gid] = None
        self.counts.update(gpu_hits=gpu_hits, restores=len(hits)-gpu_hits,
                           prefill_tokens=length-PAGE*len(hits))
        return len(hits), gpu_hits

    def finish(self):
        counts = self.counts.copy()
        counts["unread_at_end"] = sum(n == 0 for n in self.host.values())
        if counts["stores"] != counts["read_stores"] + counts["unread_at_eviction"] + counts["unread_at_end"]:
            raise ValueError("host generation ledger does not reconcile")
        return counts


def sim_requests(requests, slots, host_slots, window, writer, placements=None, context_limit=None):
    lanes = {arm:[Lane(slots, host_slots, arm, window) for _ in range(2)] for arm in ARMS}
    all_on_selective_lanes = [Lane(slots, host_slots, "all", window) for _ in range(2)]
    totals = {arm:Counter() for arm in ARMS}
    last_seen = {}
    intervals = []
    for request in requests:
        rid = request.line_id
        n, out = request.input_length, request.output_length
        status = "ok"
        if n <= 0 or out <= 0:
            status = "zero_length"
        elif n + out > (context_limit or slots * PAGE):
            status = "context_limit"
        keys = request.page_keys(include_last_full=True)
        eligible = (n-1)//PAGE if n else 0
        first = keys[0] if eligible else None
        previous = last_seen.get(first)
        interval = request.timestamp_ms-previous if previous is not None else None
        if first is not None:
            last_seen[first] = request.timestamp_ms
        if interval is not None:
            intervals.append(interval)
        for arm, pool in lanes.items():
            count = totals[arm]
            count.update(arrivals=1, input_tokens=n, output_tokens=out)
            if status != "ok":
                count[status] += 1
                writer.writerow((rid,request.timestamp_ms,arm,status,"",n,out,interval,"","","","",""))
                continue
            # A serial empty queue reduces work to one-page GPU affinity and the
            # ordinary round-robin tie break. Overrides support observed GPU lanes.
            lane = (placements[arm][rid] if placements is not None else
                    min(range(2), key=lambda i: (first not in pool[i].gpu, (i-rid) % 2)))
            state = pool[lane]
            before = state.counts["stores"]
            actual, gpu = state.run(rid,n,out,keys)
            extra = fewer = 0
            if arm == "selective":
                alternative, _ = all_on_selective_lanes[lane].run(rid,n,out,keys)
                extra = PAGE * max(0, alternative-actual)
                fewer = PAGE * max(0, actual-alternative)
            count.update(completed=1, admitted_input_tokens=n, admitted_output_tokens=out,
                         extra_recompute_same_lane=extra, fewer_recompute_same_lane=fewer)
            writer.writerow((rid, request.timestamp_ms, arm, status, lane,n,out,interval,
                             gpu,actual-gpu,state.counts["stores"]-before,extra,fewer))
    report = {}
    for arm, pool in lanes.items():
        count = totals[arm]
        for lane in pool:
            count.update(lane.finish())
        for name in ("stores","restores","read_stores","gpu_hits","unread_at_eviction","unread_at_end",
                     "extra_recompute_same_lane","fewer_recompute_same_lane","prefill_tokens"):
            count.setdefault(name,0)
        count.update(d2h_bytes=count["stores"]*PAGE_BYTES,h2d_bytes=count["restores"]*PAGE_BYTES,
                     unused_bytes=(count["unread_at_eviction"]+count["unread_at_end"])*PAGE_BYTES)
        report[arm] = dict(sorted(count.items()))
    return dict(arms=report, first_page_revisit_interval_ms=dict(count=len(intervals),
                median=median(intervals) if intervals else None,
                maximum=max(intervals,default=None)))


FIELDS = ("line","arrival_ms","arm","status","lane","input","output","known_first_page_gap_ms",
          "gpu_hits","cpu_hits","stores","extra_recompute_same_lane","fewer_recompute_same_lane")


def run(trace_dir, dest):
    dest.mkdir(parents=True, exist_ok=True)
    files = {k:trace_dir/f"{k}_trace.jsonl.gz" for k in ("conversation","toolagent")}
    largest = max(max((r.input_length+r.output_length+PAGE-1)//PAGE for r in iter_requests(path))
                  for path in files.values())
    upper = 1 << (max(largest,160)-1).bit_length()
    result = {}
    for name,path in files.items():
        for label,slots in (("full",upper),("device",160),("window",160)):
            requests = iter_requests(path)
            if label == "window":
                # Include all arrivals tied with the pre-registered 32nd row.
                requests = window_rows(requests)
            case = f"{name}-{label}"
            target = dest/f"{case}.csv.gz"
            with target.open("wb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as zipped, TextIOWrapper(zipped,encoding="utf8",newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                result[case] = sim_requests(requests, slots, 32, 32, writer)
            result[case].update(gpu_pages_per_replica=slots,cpu_pages_per_replica=32,
                                ledger_sha256=sha256(target.read_bytes()).hexdigest(),
                                trace_sha256=sha256(gzip.decompress(path.read_bytes())).hexdigest())
            print(case, "complete", flush=True)
    (dest/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trace-dir",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    run(args.trace_dir,args.out)
