"""Offline audit. Works with Python's standard library and the frozen trace only."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

from budget import DYNAMIC, WITH_COMM, Budget, fit
from replay import TRACE
from report import summarize, token_ids, p95
from slo_bench import sequence, calibration_inputs
import workloads
import capacity_rules as rules


def read(root, name):
    path = root/name
    if path.is_file():
        return path.read_bytes()
    with gzip.open(str(path)+".gz","rb") as f:
        return f.read()


def data(root,name):
    return json.loads(read(root,name))


def lines(root,name):
    return [json.loads(row) for row in read(root,name).splitlines()]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit_window(root, *, prefix=False, end=None, start=None):
    log = lines(root,"monitor.jsonl")
    header = log[0]
    launch, = (r for r in log if r["phase"]=="launch")
    ids = [str(i) for i in launch["group"]]
    baseline = [r for r in log if r["phase"]=="baseline"]
    run = [r for r in log if r["phase"]=="run"]
    require(header["phase"]=="config" and log[-1]["phase"]=="exit" and run,"no complete guard log")
    direct = header.get("args",{}).get("lock_only",False)
    if direct:
        require(not baseline and header["args"]["idle"]==0 and
                [r["phase"] for r in log[:3]]==["config","lock_only","launch"]
                and log[1]["group"]==launch["group"], "missing direct-start lock")
    else: require(baseline,"no preflight")
    span = 0 if direct else baseline[-1]["mono"]-baseline[0]["mono"]
    def widest(rows):
        gaps = [b["mono"]-a["mono"] for a,b in zip(rows,rows[1:])]
        require(all(d>0 for d in gaps),"nonmonotonic monitoring")
        return max(gaps,default=0)
    require(direct or span >= 15 and widest(baseline) <= 2 and 0 <= launch["t"]-baseline[-1]["t"] <= 2,
            "missing continuous idle preflight")
    for r in baseline:
        for i in ids:
            c = r["cards"][i]
            require(c["gpu"]==0 and not c["pid_bytes"] and c["used"]<2**30,"busy admission")
    if not prefix:
        require(not log[-1]["reason"] and log[-1]["rc"]==0,"interrupted run")
    if end is not None:
        require(launch["t"] <= start <= end <= log[-1]["t"],"measurements outside run")
    if prefix:
        require(end is not None,"partial run requires a closing sample")
        idx = next((i for i,r in enumerate(run) if r["t"]>=end),None)
        require(idx is not None,"no trailing guard for partial run")
        run = run[:idx+1]
    for r in run:
        for i in ids:
            require(not r["cards"][i]["outside"],"foreign/unclassified activity")
    require(widest(run)<=2 and 0 <= run[0]["t"]-launch["t"] <= 2 and
            (prefix or 0 <= log[-1]["t"]-run[-1]["t"] <= 2),"gap >2 s in monitoring")
    require(all(any(r["cards"][i]["pid_bytes"] for r in run) for i in ids),
            "missing GPU process evidence")
    return dict(group=launch["group"],visible=",".join(header["uuids"][i] for i in ids),
                baseline_s=span,baseline_samples=len(baseline),run_samples=len(run),
                max_sample_period_s=widest(run),prefix_only=prefix,exit_reason=log[-1]["reason"],
                max_bytes=[max(r["cards"][i]["used"] for r in run) for i in ids])


def metrics(rows, requests):
    base = summarize(rows,requests,sse=True)
    ttfts, tpot, stalls, issues = [], [], [], Counter()
    scheduled_pass = 0
    for r in rows:
        first = r["events"][0][0]
        ttfts.append(first)
        gaps = [b[0]-a[0] for a,b in zip(r["events"], r["events"][1:])]
        peak = max(gaps)
        stalls.append(peak)
        tpot.append((r["events"][-1][0]-first)/(len(token_ids(r))-1))
        issues[("both" if peak>100 else "first") if first>250 else
               ("stall" if peak>100 else "pass")] += 1
        scheduled_pass += int(first+r["lag_ms"] <= 250 and peak <= 100)
    duration = max(r["end"] for r in rows)-min(r["start"] for r in rows)
    return dict(**base,complete=len(rows),failures=dict(issues),ttft_p95_ms=p95(ttfts),
                worst_ttft_ms=max(ttfts),tpot_p95_ms=p95(tpot),gap_p95_ms=p95(stalls),
                stalled=sum(x>100 for x in stalls),pass_fraction=base["passed"]/len(rows),
                scheduled_pass=scheduled_pass,elapsed_s=duration,output_tps=sum(
                    r["max_tokens"] for r in requests)/duration)


def diff_outputs(a,b):
    require(len(a)==len(b),"missing output pair")
    forks = []
    for x,y in zip(a,b):
        left, right = token_ids(x),token_ids(y)
        require(x["id"]==y["id"] and len(left)==len(right),"not the same request/budget")
        fork = next((j for j,(u,v) in enumerate(zip(left,right)) if u!=v),None)
        if fork is not None:
            forks.append(dict(id=x["id"],first_step=fork+1,a=left[fork],b=right[fork]))
    return dict(same=len(a)-len(forks),pairs=len(a),forks=forks)


def verify_case(tag,mode,records,limit,profile,reqs,rows,warm):
    arrivals = [r for r in records if r["kind"]=="arrive"]
    switches = [r["mode"] for r in records if r["kind"]=="arm"]
    require(switches==[mode] and len(arrivals)==len(reqs)+len(warm),f"{tag}: wrong trial boundary")
    ids = {}
    for r in arrivals:
        require(r["salt"]==tag and r["rid"].startswith("cmpl-"+tag+"-"),"wrong cache namespace")
        key = "-".join(r["rid"][len("cmpl-"+tag+"-"):].split("-")[:2])
        require(key not in ids,"duplicate request")
        ids[key] = r
    for stage, requests in (("warm",warm),("req",reqs)):
        for q in requests:
            request = ids[f"{stage}-{q['id']}"]
            require(request["length"]==len(q["token_ids"]),"prompt length mismatch")
    all_steps = [r for r in records if r["kind"]=="step"]
    actual = Counter(k for r in all_steps for k in r["emitted"])
    expected = {ids[f"{stage}-{q['id']}"]["rid"]:q["max_tokens"]
                for stage, group in (("warm",warm),("req",reqs)) for q in group}
    require(actual==expected,f"{tag}: emitted token ledger mismatch")
    scored_ids = {ids[f"req-{q['id']}"]["rid"] for q in reqs}
    steps = [r for r in all_steps if scored_ids.intersection(r["work"])]
    require(steps and all(set(r["work"])<=scored_ids for r in steps),"incomplete trial or warmup overlap")
    work = Counter()
    cache = {}
    for step in steps:
        work.update(step["work"])
        cache.update(step.get("cached",{}))
    preemptions = sum(len(s.get("preemptions",())) for s in steps)
    by_req = {}
    for q in reqs:
        rid = ids[f"req-{q['id']}"]["rid"]
        # Standard greedy AR produces the first output at the end of prefill.
        # A net saving is only identified with prefix hits if the engine
        # reports them and no request had to be recomputed after preemption.
        saved = len(q["token_ids"])+q["max_tokens"]-1-work[rid]
        by_req[q["id"]] = dict(scheduled=work[rid],net=saved,reported=cache.get(rid))
    equal = sum(r["reported"]==r["net"] for r in by_req.values())
    verify = Budget(profile,mode) if mode in DYNAMIC else None
    for step in steps:
        require(sum(step["work"].values())==step["tokens"] and
                0<step["tokens"]<=step["cap"]<=limit and
                step["start"]<=step["t"],"invalid step or cap")
        if verify:
            z = step["plan"]
            covered = z.get("covered",False)
            require(not covered or (verify.balanced and step["pending"]==1 and z["decodes"]>0),
                    "invalid pipeline coverage")
            result = verify.choose(limit,z["decodes"],z["gap_ms"],z["age_ms"],z["pending_ms"],
                                   covered,remaining=z.get("remaining"))
            if mode in ("stepaware","stepfit"):
                require((z["head_id"] is None)==(z["remaining"] is None),"partial head snapshot")
                if z["head_id"] is not None:
                    require(z["head_id"] in scored_ids and z["decodes"] and z["age_ms"] is not None,
                            "head outside mixed step")
            effective = limit if mode=="shadow" else result.cap
            require(effective==step["cap"] and all(z[k]==v for k,v in vars(result).items()) and
                    verify.estimate(step["tokens"])[0]==step["predicted_ms"],"irreproducible decision")
        else:
            fixed = int(mode[5:]) if mode.startswith("fixed") else limit
            require(step["cap"]==min(fixed,limit),"wrong native step ceiling")
    sse_lag = []
    engine_gaps = []
    activity = {}
    if "callback_cpu" in steps[0]:
        require(len({s["callback_thread"] for s in steps})==1,"callback thread changed")
        wall = steps[-1]["callback_mono"]-steps[0]["callback_mono"]
        cpu = steps[-1]["callback_cpu"]-steps[0]["callback_cpu"]
        require(wall>0 and 0<=cpu<=wall+.001,"inconsistent callback clocks")
        activity = dict(callback_span_s=wall,callback_cpu_s=cpu)
    for row in rows:
        rid = ids[f"req-{row['id']}"]["rid"]
        emitted = [s["t"] for s in steps if rid in s["emitted"]]
        require(row["start"]-.01<=emitted[0] and emitted[-1]<=row["end"]+.01,"time mismatch")
        sse_lag.append((row["start"]-emitted[0])*1000+row["events"][0][0])
        engine_gaps.append(max(b-a for a,b in zip(emitted,emitted[1:]))*1000)
    return dict(steps=len(steps),work=sum(s["tokens"] for s in steps),
                net_saved=sum(r["net"] for r in by_req.values()),preemptions=preemptions,
                reported_cache_count=len(cache),matched_cache_count=equal,
                work_by_request=by_req,
                max_tokens=max(s["tokens"] for s in steps),max_batch=max(len(s["work"]) for s in steps),
                reasons=dict(Counter(s["plan"].get("reason","upstream") for s in steps)),
                caps=dict(Counter(s["cap"] for s in steps)),engine_gap_p95_ms=p95(engine_gaps),
                engine_to_first_sse_p95_ms=p95(sse_lag),
                controller_p95_us=p95(s["control_us"] for s in steps),
                controller_sum_ms=sum(s["control_us"] for s in steps)/1000,
                upstream_sum_ms=sum(s["stock_us"] for s in steps)/1000,**activity,
                scheduler_p95_us=p95(s["schedule_us"] for s in steps),
                step_total_p95_ms=p95(s["total_ms"] for s in steps),
                pending_steps=sum(s["pending"]>0 for s in steps))


def smoke_check(root):
    """Only validate delivery and engine accounting. Never score a small smoke as a full replay."""
    plan = data(root,"plan.json")
    require(plan["smoke"] and plan["trace"]==sha256(TRACE.read_bytes()).hexdigest(),"not this smoke test")
    trace = json.loads(TRACE.read_bytes())
    reqs = trace["requests"][:6]
    stock = plan["stock"]
    steps = [] if stock else lines(root,"steps.jsonl")
    if stock:
        require("--scheduler-cls" not in plan["command"] and plan["arms"]==[stock],"modified stock run")
    else:
        require(steps[0]["kind"]=="init","missing scheduler log")
    require(data(root,"finished.json")["cells"]==len(plan["runs"]),"incomplete smoke")
    comm = data(root,"communication.json") if set(plan["arms"]).intersection(WITH_COMM) else None
    profile = fit(steps,plan["reps"],comm) if set(plan["arms"]).intersection(DYNAMIC) else None
    checks = {}
    outputs = {}
    for item in plan["runs"]:
        tag = item["case"]
        rows = data(root,tag+".json")
        # Structural validation, including the usage counters and event timestamps.
        summarize(rows,reqs,sse=True)
        checks[tag] = dict(completed=len(rows),output_tokens=sum(len(token_ids(r)) for r in rows))
        if not stock:
            records = [r for r in steps if r["case"]==tag]
            engine = verify_case(tag,item["mode"],records,steps[0]["limit"],profile,
                                 reqs,rows,trace["warmup"])
            checks[tag].update(steps=engine["steps"],work=engine["work"],reasons=engine["reasons"])
        key = (item["round"],item["rate"])
        peers = outputs.setdefault(key,{})
        for mode,previous in peers.items():
            checks[tag]["compared_to_"+mode] = diff_outputs(previous,rows)
        peers[item["mode"]] = rows
    return dict(cpu=plan["cpu"],stock=stock,usage="functional_only",checks=checks)


def audit(root, prefix=False):
    plan = data(root,"plan.json")
    trace = workloads.prepare(plan.get("inputs","original"))
    if "inputs" in plan or "effective_sha" in plan:
        require(plan["effective_sha"]==workloads.digest(trace),"altered request sequence")
    require(plan["trace"]==sha256(TRACE.read_bytes()).hexdigest(),"wrong input trace")
    # MODEL may be a snapshot or a differently named mount. Verify the model
    # by digest; the run wrapper and analysis4 check all 12 frozen files too.
    require(not plan["smoke"] and plan.get("model_config")=="8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
            "not the complete Qwen3-4B workload")
    reqs = trace["requests"]
    require(Counter(r["max_tokens"] for r in reqs)=={128:16,8:48},"wrong output mix")
    expected = list(sequence(plan["arms"],plan["rates"],plan["rounds"],plan["offset"]))
    if rules.applicable(plan) and not prefix:
        decision=rules.bridge(root,expected)
        require(decision==data(root,"bridge.json"),"wrong precommitted transition")
        if decision["extend"]:
            expected.extend(sequence(plan["arms"],[10],plan["rounds"],plan["offset"]))
    require(expected==plan["runs"],"unexpected round order")
    cmd = plan["command"]
    def arg(k):
        return cmd[cmd.index(k)+1]
    require(arg("--dtype")=="bfloat16" and arg("--max-model-len")=="1024" and
            arg("--max-num-seqs")=="16" and arg("--tensor-parallel-size")==str(plan["tp"]) and
            all(k in cmd for k in ("--enable-prefix-caching","--enable-chunked-prefill","--enforce-eager"))
            and ("--disable-custom-all-reduce" in cmd)==(plan["route"]=="nccl"),"bad engine arguments")
    stock = plan["stock"]
    require(("--scheduler-cls" in cmd)==(not stock),"stock scheduler changed")
    profile = None
    init = None
    records = {}
    if stock:
        require(plan["arms"]==[stock],"wrong stock arm")
        if stock.startswith("fixed"):
            require(arg("--max-num-batched-tokens")==stock[5:],"wrong stock budget")
        else:
            require("--max-num-batched-tokens" not in cmd,"stock budget overridden")
        if stock=="adaptive":
            require("--long-prefill-token-threshold-adaptive" in cmd and
                    arg("--long-prefill-token-threshold")=="128","adaptive flag absent")
    else:
        steps = lines(root,"steps.jsonl")
        init = steps[0]
        require(init["kind"]=="init" and init["tp"]==plan["tp"] and
                init["asynchronous"]!=plan["cpu"] and init["seqs"]==16 and
                not init["adaptive"] and not init["threshold"],"unexpected scheduler config")
        for row in steps:
            records.setdefault(row["case"],[]).append(row)
        if set(plan["arms"]).intersection(DYNAMIC):
            comm = data(root,"communication.json") if set(plan["arms"]).intersection(WITH_COMM) else None
            profile = fit(steps,plan["reps"],comm)
            require(json.loads(json.dumps(profile))==data(root,"profile.json"),"bad timing profile")
            calibration = data(root,"profile.warm.json")
            require([r["id"] for r in calibration]==[q["id"] for q in calibration_inputs(plan["reps"])]
                    and all(len(token_ids(r))==1 for r in calibration),"missing calibration")
    cells = {}
    groups = {}
    last = 0
    for item in expected:
        name,mode = item["case"],item["mode"]
        try:
            rows = data(root,name+".json")
        except FileNotFoundError:
            if prefix:
                break
            raise
        details = metrics(rows,reqs)
        warm = data(root,name+".warm.json")
        require(len(warm)==4 and all(len(token_ids(r))==q["max_tokens"] and r["id"]==q["id"]
                for r,q in zip(warm,trace["warmup"])),"warmup mismatch")
        require(last<min(r["start"] for r in warm) and
                max(r["end"] for r in warm)<min(r["start"] for r in rows),"overlapping arms")
        last = max(r["end"] for r in rows)
        scheduled = [r["start"]-r["lag_ms"]/1000-i/item["rate"] for i,r in enumerate(rows)]
        require(max(scheduled)-min(scheduled)<.005,"arrival trajectory drift")
        if not stock:
            details["engine"] = verify_case(name,mode,records[name],init["limit"],profile,
                                             reqs,rows,trace["warmup"])
        cells[name] = details
        groups.setdefault((item["round"],item["rate"]),{})[mode] = (rows,details)
    require(bool(cells),"no complete trials")
    if not prefix:
        require(data(root,"finished.json")["cells"]==len(expected),"short run")
    window = None if plan["cpu"] else audit_window(root,prefix=prefix,start=plan["start"],end=last)
    if window:
        require(plan["gpu"]==window["visible"] and len(window["group"])==plan["tp"],"device mismatch")
    comparisons = {}
    for (i,rate),group in groups.items():
        for target in DYNAMIC:
            if target not in group:
                continue
            for control in group:
                if control in DYNAMIC and DYNAMIC.index(control)>=DYNAMIC.index(target):
                    continue
                a,b = group[control], group[target]
                ok = a[1]["valid_arrival"] and b[1]["valid_arrival"]
                fields = ("passed","goodput_rps","stalled","ttft_p95_ms","short_ttft_p95_ms",
                          "long_max_gap_p95_ms","tpot_p95_ms","worst_ttft_ms","scheduled_pass",
                          "output_tps")
                key = f"r{i}-{rate:g}-{target}-minus-{control}"
                comparisons[key] = dict(valid_arrival=ok,outputs=diff_outputs(a[0],b[0]),
                                        delta={k:b[1][k]-a[1][k] for k in fields} if ok else None)
    return dict(cpu=plan["cpu"],stock=stock,tp=plan["tp"],route=plan["route"],window=window,
                inputs=plan.get("inputs","original"),
                init=init,cells=cells,comparisons=comparisons)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--prefix",action="store_true",help="audit complete cells before an interruption")
    p.add_argument("--json",action="store_true")
    p.add_argument("--smoke",action="store_true",help="check the six-request functional run")
    a = p.parse_args()
    if a.smoke:
        print(json.dumps(smoke_check(a.root),indent=2))
        raise SystemExit(0)
    out = audit(a.root,a.prefix)
    if a.json:
        print(json.dumps(out,indent=2))
    else:
        print({k:v for k,v in out.items() if k not in ("cells","comparisons")})
        print("case /64 valid goodput TTFT-p95 shortTTFT-p95 longMaxGap-p95 stalled TPOT-p95 ms")
        for key,v in out["cells"].items():
            print(key,v["passed"],v["valid_arrival"],*(round(v[k],3) for k in (
                "goodput_rps","ttft_p95_ms","short_ttft_p95_ms","long_max_gap_p95_ms",
                "stalled","tpot_p95_ms")))
        for key,v in out["comparisons"].items():
            print(key,v["outputs"]["same"],"identical",v["delta"] and
                  {k:round(v["delta"][k],3) for k in ("passed","goodput_rps")})
