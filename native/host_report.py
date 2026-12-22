"""Relate an optional CPU placement trace to scored vLLM service cells."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from slo_report import audit, data, lines, require


def expand(s):
    for group in s.split(","):
        ends = list(map(int,group.split("-")))
        yield from range(ends[0],ends[-1]+1)


def interval(records, begin, end, nodes):
    """Only deltas whose endpoints are both in this cell. No extrapolation."""
    picked = [(t,r) for t,r in records if begin <= t <= end]
    if len(picked) < 2:
        return None
    elapsed = picked[-1][0]-picked[0][0]
    cpus = [x["cpu"] for _,x in picked]
    at_node = [nodes[cpu] for cpu in cpus]
    def delta(k):
        vals = [x[k] for _,x in picked]
        require(all(a<=b for a,b in zip(vals,vals[1:])), "counter went backwards: "+k)
        return vals[-1]-vals[0]
    return dict(samples=len(picked),wall_s=elapsed,cell_fraction=elapsed/(end-begin),
                max_spacing_s=max(b[0]-a[0] for a,b in zip(picked,picked[1:])),
                cpu_s=delta("runtime_ns")/1e9,queue_s=delta("runqueue_ns")/1e9,
                slices=delta("slices"),nodes=dict(Counter(at_node)),
                switches=sum(a!=b for a,b in zip(at_node,at_node[1:])),
                cpus=dict(Counter(cpus)))


def analyze(root,prefix=False):
    result = audit(root,prefix)
    require(result["window"] is not None,"expected a GPU window")
    host = lines(root,"host.jsonl")
    guard = lines(root,"monitor.jsonl")
    launcher, = (r["pid"] for r in guard if r["phase"]=="launch")
    require(host[0]["phase"]=="start" and
            [r["group"] for r in host if r["phase"]=="attached"]==[launcher],
            "wrong monitoring source")
    source = {r["t"]:r for r in guard if r["phase"]=="run"}
    nodes = {cpu:n for n,text in host[0]["nodes"].items() for cpu in expand(text)}
    workers = defaultdict(list)
    for h in host:
        if h["phase"]!="worker":
            continue
        record = source[h["source"]]
        require(0 <= h["t"]-h["source"] <= 2,"stale attribution")
        for r in h["threads"]:
            require(any(str(r["pid"]) in c["pid_bytes"] and r["pid"] not in c["outside"]
                        for c in record["cards"].values()),"unattributed pid")
            # vLLM renames Worker to Worker_TP after process-group setup.
            # The task name can change without a new PID or creation time.
            workers[(r["pid"],r["created"])].append((h["t"],r))
    named = {"%d-%s-%s"%(pid,birth,v[-1][1]["task"]):v
             for (pid,birth),v in workers.items()}
    table = {}
    for case,c in result["cells"].items():
        requests = data(root,case+".json")
        begin = min(row["start"] for row in requests)
        end = max(row["end"] for row in requests)
        table[case] = dict(valid=c["valid_arrival"],ttft=c["ttft_p95_ms"],goodput=c["goodput_rps"],
                          tokens_s=c["output_tps"],
                          by_worker={pid:interval(v,begin,end,nodes) for pid,v in named.items()})
    return table


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--prefix",action="store_true")
    p.add_argument("--json",action="store_true")
    a = p.parse_args()
    out = analyze(a.root,a.prefix)
    if a.json:
        print(json.dumps(out,indent=2))
    else:
        print("case worker CPU_s queue_s sampled_span_s fraction token/s samples_by_node")
        for case,c in out.items():
            for pid,q in c["by_worker"].items():
                if q is None:
                    print(case,pid,"missing")
                    continue
                print(case,pid,*(round(q[k],3) for k in ("cpu_s","queue_s","wall_s","cell_fraction")),
                      round(c["tokens_s"],2),q["nodes"])
