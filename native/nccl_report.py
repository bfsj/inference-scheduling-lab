"""Check NCCL rank pairing, NVML coverage and reported channel transports."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median

from budget import AR_SITES, Budget, fit, percentile
from collectives import OPS, TOKENS, summarize
from slo_report import audit, audit_window, data, lines, require
from route_probe import parse_torch_trace
from report import token_ids


def paths(root):
    # Do not infer an active transport from NCCL device/plugin discovery.
    counts = Counter()
    for path in sorted(root.glob("nccl-*.log")):
        for line in path.read_text(encoding="utf8",errors="replace").splitlines():
            if "Channel" in line and " via " in line and "->" in line:
                label = line.rsplit(" via ",1)[1].strip()
                counts[label] += 1
    return dict(counts)


def audit_collectives(root):
    stats = summarize(root)
    plan = data(root,"collectives.json")
    require(plan["rounds"]==8 and plan["repeats"]==40 and plan["warmup"]==8 and
            plan["width"]==2560 and plan["tokens"]==list(TOKENS) and plan["dtype"]=="bfloat16",
            "not the declared protocol")
    raw = [lines(root,f"rank-{r}.jsonl") for r in (0,1)]
    first = min(r[0]["t"] for r in raw)
    last = max(r[-1]["end"] for r in raw)
    guard = audit_window(root,start=plan["start"],end=last)
    devices = [data(root,f"device-{i}.json") for i in (0,1)]
    require(guard["visible"]==plan["visible"] and
            ",".join(map(str,guard["group"]))==plan["group"],"rank mapping differs")
    monitor = lines(root,"monitor.jsonl")
    for i,r in enumerate(raw):
        require(all(a["end"]<=b["t"] for a,b in zip(r,r[1:])),"overlap inside one rank")
        require(all(a["t"]>=plan["start"] for a in r),"rank measurements before plan")
        pid = str(devices[i]["pid"])
        gpu = str(guard["group"][i])
        observations = [row for row in monitor if row["phase"]=="run" and
                        pid in row["cards"][gpu]["pid_bytes"]]
        require(any(first-.5<=o["t"]<=last+.5 for o in observations),"rank not seen by monitor")
        require(devices[i]["nccl"]==devices[0]["nccl"],"different NCCL versions")
    if (root/"timings.json").exists():
        require(stats==data(root,"timings.json"),"saved timings differ from two ranks")
    return dict(window=guard,devices=devices,channels=paths(root),
                first=first,last=last,count_per_rank=len(raw[0]),stats=stats)


def compare(a,b):
    result = {}
    for op in OPS:
        rows = {}
        for n in TOKENS:
            key = str(n)
            x,y = [r["stats"][op][key]["event_us"] for r in (a,b)]
            rows[key] = dict(median_ratio_b_to_a=y["median"]/x["median"],
                             ranges_overlap=max(x["lo"],y["lo"])<=min(x["hi"],y["hi"]))
        result[op] = rows
    return result


def calibration(stats):
    """Risk input before the per-service half-step cap. Keep every round."""
    def excess(xs):
        return AR_SITES*max(0.,percentile(xs,.75)-median(xs))/1000
    rows = {}
    for n in TOKENS:
        record = stats["all_reduce"][str(n)]
        xs = record["event_us"]["rounds"]
        omitted = [excess(xs[:i]+xs[i+1:]) for i in range(len(xs))]
        rows[n] = dict(event_us=median(xs),host_us=record["wall_us"]["median"],
                       p75_us=percentile(xs,.75),margin_ms=excess(xs),
                       leave_one_out_ms=[min(omitted),max(omitted)])
    return rows


def route_info(root):
    raw = (root/"server.log").read_text(encoding="utf8",errors="replace").splitlines()
    lines_of_interest = [x for x in raw if re.search(
        r"all[-_ ]?reduce (?:is disabled|backends?)|using (?:the )?.*all[-_ ]?reduce backend|"
        r"using nccl|p2p (?:access|capability)"," ".join(x.split()),re.I)]
    return dict(channels=paths(root),evidence=lines_of_interest)


def sensitivity(root, prefix=False):
    """Vary only the risk calibration at recorded states, not the trajectory."""
    report = audit(root,prefix)
    plan = data(root,"plan.json")
    require(plan["tp"]==2 and plan["nccl_input"] and not plan["stock"], "need a calibrated TP run")
    comm = data(root,"communication.json")
    require(comm==audit_collectives(root.parent/plan["nccl_input"])["stats"],
            "calibration differs from paired ranks")
    steps = lines(root,"steps.jsonl")
    profile = data(root,"profile.json")
    first = Budget(profile,"balanced")
    limit = report["init"]["limit"]
    samples = []
    for s in steps:
        cell = report["cells"].get(s["case"])
        if (not cell or not cell["valid_arrival"] or s["kind"]!="step" or
                not s["case"].endswith(("-balanced","-balanced_comm")) or
                "-req-" not in next(iter(s["work"]))):
            continue
        z = s["plan"]
        if z["decodes"] and z["age_ms"] is not None:
            args = (limit,z["decodes"],z["gap_ms"],z["age_ms"],z["pending_ms"],z["covered"])
            samples.append((args,first.choose(*args).cap,s["tokens"]))
    require(samples,"no mixed steps")
    isolated = [s for s in steps if s["case"]=="profile"]
    checks = []
    for omit in (None,*range(8)):
        # Omit the same block index at every message size.
        timings = {}
        for n,item in comm["all_reduce"].items():
            xs = item["event_us"]["rounds"]
            require(len(xs)==8,"expected eight blocks")
            timings[n] = dict(event_us=dict(rounds=[t for i,t in enumerate(xs) if i!=omit]))
        candidate = Budget(fit(isolated,plan["reps"],dict(all_reduce=timings)),"balanced_comm")
        caps = [candidate.choose(*args).cap for args,_,_ in samples]
        checks.append(dict(omitted_round=omit,cost_960_ms=candidate.estimate(960)[0],
            changed=sum(c!=plain for c,(_,plain,_) in zip(caps,samples)),
            below_observed=sum(c<n for c,(_,_,n) in zip(caps,samples)),
            caps=dict(Counter(caps))))
    return dict(states=len(samples),checks=checks)


def check_trace_ranks(files):
    # vLLM 0.32.0 GPUWorker uses get_worker_rank_suffix(global_rank=...).
    # Two profiler files from the same rank do not constitute a TP=2 pair.
    names = []
    for path in files:
        label = path.name.split(".",1)[0]
        found = re.search(r"(?:^|_)rank([0-9]+)$",label)
        require(found is not None,"trace file has no rank suffix")
        rank = int(found.group(1))
        tp = re.search(r"(?:^|_)tp([0-9]+)(?:_|$)",label)
        require(tp is None or int(tp.group(1)) == rank, "unexpected TP versus global rank")
        names.append(rank)
    require(sorted(names)==[0,1],"need one profile from each TP worker")
    return names


def audit_profile(root):
    probe = data(root,"probe.json")
    req = data(root,"response.json")
    require(probe["tp"]==2 and probe["profiler"]=="torch" and probe["model"]=="Qwen3-4B",
            "wrong profiling plan")
    args = probe["command"]
    require("--scheduler-cls" not in args and
            ("--disable-custom-all-reduce" in args)==(probe["route"]=="nccl"),
            "wrong native route")
    require(req["input_tokens"]==probe["prompt"]==128 and
            sum(len(ids) for _,ids in req["events"])==probe["output"]==4,
            "incomplete model invocation")
    window = audit_window(root,start=req["start"],end=req["end"])
    require(window["visible"]==probe["gpu"] and len(window["group"])==2,"wrong device pair")
    files = sorted(x for x in (root/"profile").rglob("*.json*") if "trace.json" in x.name)
    ids = check_trace_ranks(files)
    traces = [parse_torch_trace(path) for path in files]
    require(len(traces)==2 and traces==data(root,"calls.json"),"missing or modified rank trace")
    return dict(route=probe["route"],window=window,logs=route_info(root),
                ranks=[dict(rank=i,**trace) for i,trace in zip(ids,traces)])


def compare_profiles(a,b):
    """Only compare the independent profiler probes, never service throughput."""
    meta = [data(root,"probe.json") for root in (a,b)]
    require({p["route"] for p in meta}=={"auto","nccl"},"need default and disabled custom AR")
    for k in ("gpu","shape","versions","python","model","prompt","output","tp","profiler"):
        require(meta[0][k]==meta[1][k],"mismatch: "+k)

    def canonical(plan):
        cmd = list(plan["command"])
        cmd[cmd.index("--port")+1] = "<port>"
        cfg = json.loads(cmd.pop(cmd.index("--profiler-config")+1))
        del cfg["torch_profiler_dir"]
        return [v for v in cmd if v!="--disable-custom-all-reduce"],cfg

    require(canonical(meta[0])==canonical(meta[1]),"inconsistent profile settings")
    runs = [audit_profile(root) for root in (a,b)]
    outputs = [token_ids(data(root,"response.json")) for root in (a,b)]
    summary = {}
    for run,ids in zip(runs,outputs):
        summary[run["route"]] = dict(output=ids,channels=run["logs"]["channels"],ranks={
            rank["rank"]:dict(communication={k:v for k,v in rank["counts"].items() if k!="other"},
                              sum_kernel_us={k:v for k,v in rank["sum_kernel_us"].items() if k!="other"},
                              names=rank["names"])
            for rank in run["ranks"]})
    return dict(output_equal=outputs[0]==outputs[1],traces=summary)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--compare",type=Path)
    p.add_argument("--route",action="store_true",help="inspect a model launch, not the microbenchmark")
    p.add_argument("--profile",action="store_true",help="validate a native PyTorch TP trace")
    p.add_argument("--margin",action="store_true",help="recompute the scheduler input before clipping")
    p.add_argument("--sensitivity",action="store_true",help="leave one NCCL block out on stored service states")
    p.add_argument("--prefix",action="store_true",help="verified interrupted prefix for --sensitivity")
    p.add_argument("--json",action="store_true")
    args = p.parse_args()
    if args.sensitivity:
        print(json.dumps(sensitivity(args.root,args.prefix),indent=2))
        raise SystemExit(0)
    if args.profile:
        report = compare_profiles(args.root,args.compare) if args.compare else audit_profile(args.root)
        print(json.dumps(report,indent=2))
        raise SystemExit(0)
    if args.route:
        print(json.dumps(route_info(args.root),indent=2))
        raise SystemExit(0)
    a = audit_collectives(args.root)
    if args.margin:
        print(json.dumps(calibration(a["stats"]),indent=2))
    elif args.compare:
        b = audit_collectives(args.compare)
        print(json.dumps(compare(a,b),indent=2))
    elif args.json:
        print(json.dumps(a,indent=2))
    else:
        print(a["window"],"channel lines:",a["channels"])
        print("tokens | logical KiB | AllReduce / AllGather / ReduceScatter in us (min/median/max)")
        for n in TOKENS:
            values = [a["stats"][op][str(n)]["event_us"] for op in OPS]
            print(n,n*5,*["{lo:.2f}/{median:.2f}/{hi:.2f}".format(**x) for x in values],sep=" | ")
