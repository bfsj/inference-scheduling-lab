"""Offline TP=2 replay audit. Standard library only. All time units in tables are ms."""
import argparse,csv,hashlib,io,json,sys,tempfile,zipfile
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median
from checks import checks,ROOT,SOURCE,TRACE
from guard_check import ownership
from workloads import prepare
from capacity_rules import MODES,RATES,applicable,grade,frontier
from slo_report import audit, data, lines, require, diff_outputs, token_ids, calibration_inputs, p95
from first_token import decompose

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def json_bytes(data):
    return (json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode()

def csv_bytes(rows):
    out=io.StringIO()
    if rows:
        cols=list(rows[0])
        wr=csv.DictWriter(out,cols,lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    return out.getvalue().encode()

def warmup(root,tag,spec,records,after):
    rows=data(root,tag+".warm.json")
    arrivals=[r for r in records if r["kind"]=="arrive" and "-warm-" in r["rid"]]
    emitted=Counter(r for s in records if s["kind"]=="step" for r in s["emitted"])
    for row,req,a in zip(rows,spec,arrivals,strict=True):
        rid=a["rid"]
        require(after<row["start"]<row["end"] and row["id"]==req["id"] and a["salt"]==tag and
                rid.startswith(f"cmpl-{tag}-warm-{req['id']}-") and
                row["input_tokens"]==a["length"]==len(req["token_ids"]) and
                len(token_ids(row))==emitted[rid]==req["max_tokens"],"bad warmup "+tag)
        after=row["end"]
    return after

def fixed(root,plan):
    require(applicable(plan) and plan["tp"]==2 and plan["reps"]==4 and plan["route"]=="auto" and
            not plan['stock'] and not plan['cpu'] and not plan['nccl_input'] and
            plan["client_force_close"] and plan["effective_sha"]==TRACE and
            plan["versions"]["vllm"]=="0.32.0","changed workload or scheduler")
    name=root.name
    logs=root.parents[1]/'logs'
    versions,src=[json.loads(s) for s in (logs/(name+'.info')).read_text().splitlines() if s.startswith('{')]
    require(src==SOURCE and all(versions[k]==v for k,v in plan['versions'].items()),"wrong runtime")
    models={line.split('  ',1)[1] for line in (ROOT/'model.sha256').read_text().splitlines()}
    checksums=(logs/(name+'.model')).read_text().splitlines()
    require(len(models)==len(checksums)==12 and {x+': OK' for x in models}==set(checksums),"wrong model")
    expected={'budget.py','latency_scheduler.py','slo_bench.py','runtime.py','collectives.py','workloads.py','capacity_rules.py'}
    require(set(plan["source"])==expected and all(digest(ROOT/"repo/native"/k)==v for k,v in plan["source"].items()),
            "scheduler source hash mismatch")
    m=lines(root,'monitor.jsonl')[0]
    ids=plan['gpu'].split(',')
    require(len(ids)==len(set(ids))==2 and plan['group']==','.join(map(str,m['args']['groups'][0])) and
            all('4090' in s for s in m['devices'].values()) and m['args']['lock_only'] and
            m['args']['idle']==0 and m['args']['groups']==[list(map(int,plan['group'].split(',')))],
            "wrong physical topology or launch")
    return dict(versions=versions,upstream=src,devices=m["devices"],driver=m["driver"],
                gpu=plan['gpu'],affinity=plan["affinity"],env=plan["env"])

def active_threshold(step,mode,init):
    n=step["running"]+step["waiting"]
    require(step["adaptive"]==(mode=="adaptive") and step["threshold"]==(128 if mode=="adaptive" else 0),
            "wrong long-prefill configuration")
    return max(128,init["input_limit"]//n) if mode=="adaptive" and n>1 else 0

def inspect_steps(case,mode,engine,records,init,outputs):
    """Check true splits using the output callback's cached count and allocation per schedule."""
    prefix="cmpl-"+case+"-req-"
    left={}
    short=larger=eligible=fit=closed=0
    clipped=set()
    flag=[]
    for rec in records:
        if rec["kind"]=="arrive" and rec["rid"].startswith(prefix):
            rid=rec["rid"]
            i=int(rid[len(prefix):].split('-')[0])
            hit=engine["work_by_request"][i]
            require(hit["net"]==hit["reported"] and 0<=hit["net"]<rec["length"],"cache ledger")
            left[rid]=rec["length"]-hit["net"]
        if rec["kind"]!="step":continue
        threshold=active_threshold(rec,mode,init)
        if not any(rid.startswith(prefix) for rid in rec["work"]):continue
        require(not rec["preemptions"],"preemptions change the replay ledger")
        if rec["plan"].get("reason")=="finish":
            fit+=1
            z=rec["plan"]
            closed+=int(rec["work"].get(z["head_id"])==z["remaining"] and z["head_id"] in rec["emitted"])
        for rid,n in rec["work"].items():
            remaining=left[rid]
            require(0<n<=max(1,remaining) and (not threshold or n<=threshold),"illegal work allocation")
            if remaining:
                # Strict non-exhaustion: exclude a potentially binding global budget.
                cut=bool(threshold and remaining>threshold and n==threshold and
                         rec["tokens"]<min(init["input_limit"],rec["cap"]))
                if threshold:
                    eligible+=1
                    flag.append(dict(case=case,step=rec["seq"],id=int(rid[len(prefix):].split("-")[0]),
                        eligible=rec["running"]+rec["waiting"],threshold=threshold,
                        remaining=remaining,given=n,step_tokens=rec["tokens"],confirmed_split=cut))
                if cut:
                    short+=1
                    larger+=int(threshold>128)
                    clipped.add(rid)
                left[rid]-=n
    require(len(left)==64 and not any(left.values()),"incomplete prefill")
    outputs.extend(flag)
    return dict(adaptive_checks=eligible,confirmed_splits=short,above128=larger,
                affected=len(clipped),finish=fit,finish_exact=closed)

def collect(root):
    plan=data(root,"plan.json")
    meta=fixed(root,plan)
    report=audit(root)
    owner=ownership(root)
    init=report["init"]
    require(init["input_limit"]==init["limit"]==2048 and owner["cells"]==len(plan["runs"]) and
            owner["min_per_cell"]>0,"missing monitoring or changed upper budget")
    records=defaultdict(list)
    for s in lines(root,"steps.jsonl"):records[s["case"]].append(s)
    trace=prepare("holdout")
    after=warmup(root,'initial',trace['warmup'],records['initial'],plan["start"])
    after=warmup(root,'profile',list(calibration_inputs(4)),records['profile'],after)
    late={(int(c["rate"]),c["round"]) for c in plan["runs"] if not report["cells"][c["case"]]["valid_arrival"]}
    out=defaultdict(list)
    db={}
    for c in plan["runs"]:
        tag=c['case']; mode=c['mode']; rate=int(c['rate']); rd=c['round']
        obj=dict(case=tag,rate=rate,round=rd,mode=mode,valid=(rate,rd) not in late)
        rows=data(root,tag+".json")
        db[rate,rd,mode]=rows
        info=report["cells"][tag]
        engine=info["engine"]
        after=warmup(root,tag,trace['warmup'],records[tag],after)
        require(after<min(r["start"] for r in rows),"warmup overlap")
        after=max(r["end"] for r in rows)
        phases=decompose(tag,rows,records[tag])
        ss=inspect_steps(tag,mode,engine,records[tag],init,out['adaptive'])
        failure=info["failures"]
        xkeys="passed scheduled_pass complete valid_arrival lag_p95_ms lag_max_ms ttft_p95_ms long_max_gap_p95_ms gap_p95_ms stalled tpot_p95_ms elapsed_s goodput_rps output_tps merged_events".split()
        out['cells'].append(dict(**obj,**{k:info[k] for k in xkeys},slo=info["passed"]>=61,
            first_only=failure.get("first",0),gap_only=failure.get("stall",0),both=failure.get("both",0),
            completed_rps=len(rows)/info["elapsed_s"],steps=engine["steps"],net_saved=engine["net_saved"],
            planned_ttft_p95_ms=p95(r["events"][0][0]+r["lag_ms"] for r in rows),**ss))
        for r in rows:
            j=r["id"];ev=r["events"]
            gap=max(b[0]-a[0] for a,b in zip(ev,ev[1:]))
            f=ev[0][0]
            phase=phases[j]
            out["requests"].append(dict(**obj,id=j,prompt=r["input_tokens"],output=len(token_ids(r)),
                lag_ms=r["lag_ms"],ttft_ms=f,max_gap_ms=gap,first_ok=f<=250,gap_ok=gap<=100,
                e2e_ms=r["e2e_ms"],queue_ms=phase["waiting"],processing_ms=phase["processing"],
                prefill_parts=phase["schedules"],cached=engine["work_by_request"][j]["net"]))
    require(after<=data(root,'finished.json')['t'] and set(r['mode'] for r in out['cells'])==set(MODES),
            "unfinished")
    require(sum(v["above128"] for v in out["cells"])>0,"adaptive splitting above 128 not verified")
    rates=sorted({r["rate"] for r in out["cells"]})
    lookup={(r["rate"],r["round"],r["mode"]):r for r in out["cells"]}
    keys="passed scheduled_pass ttft_p95_ms long_max_gap_p95_ms gap_p95_ms stalled goodput_rps output_tps elapsed_s".split()
    def compare(rate,i,a,j,b):
        left,right=(rate,i,a),(rate,j,b)
        x,y=lookup[left],lookup[right]
        pair=diff_outputs(db[left],db[right])
        key=dict(rate=rate,left=x["case"],right=y["case"],base=a,other=b,valid=x["valid"] and y["valid"])
        for f in pair["forks"]:out['forks'].append(dict(**key,**f))
        out['pairs' if i==j else 'self'].append(dict(**key,same=pair["same"],
            same_first=64-sum(f["first_step"]==1 for f in pair["forks"]),**{k:y[k]-x[k] for k in keys}))
    summary={}
    for mode in MODES:
        byrate={}
        for rate in rates:
            v=[lookup[rate,rd,mode] for rd in range(1,5)]
            same=[r['passed'] if r["valid"] else None for r in v]
            planned=[r['scheduled_pass'] if r["valid"] else None for r in v]
            byrate[rate]=dict(status=grade(same),counts=same,planned_status=grade(planned),planned_counts=planned)
            for i in (1,3):compare(rate,i,mode,i+1,mode)
        summary[mode]=dict(levels=byrate,capacity=frontier({k:v["status"] for k,v in byrate.items()}),
                           planned_capacity=frontier({k:v["planned_status"] for k,v in byrate.items()}))
    for rate in rates:
        for rd in range(1,5):
            for a,b in combinations(MODES,2):compare(rate,rd,a,rd,b)
            native,mix,fit=(lookup[rate,rd,m] for m in ("native","mixed512","stepfit"))
            def group(m):
                data={r["id"]:r for r in out["requests"] if
                      (r["rate"],r["round"],r["mode"])==(rate,rd,m)}
                require(len(data)==64,"incomplete paired IDs")
                return data
            u,v=group("mixed512"),group("stepfit")
            before,after=({i for i,r in x.items() if r["first_ok"] and r["gap_ok"]} for x in (u,v))
            d=[v[i]["ttft_ms"]-u[i]["ttft_ms"] for i in range(64)]
            diff=mix["long_max_gap_p95_ms"]-native["long_max_gap_p95_ms"]
            delta=fit["ttft_p95_ms"]-mix["ttft_p95_ms"]
            count=fit["passed"]-mix["passed"]
            require(len(after)-len(before)==count,"SLO reclassification")
            out["low_rates"].append(dict(rate=rate,round=rd,valid=(rate,rd) not in late,
                native_maxgap=native["long_max_gap_p95_ms"],fixed_maxgap=mix["long_max_gap_p95_ms"],
                fixed_minus_native_gap=diff,fixed_reduced_gap=diff<0,
                fixed_pass=mix["passed"],stepfit_pass=fit["passed"],pass_delta=count,
                fixed_ttft=mix["ttft_p95_ms"],stepfit_ttft=fit["ttft_p95_ms"],
                stepfit_minus_fixed_ttft=delta,nonloss_faster=count>=0 and delta<0,
                same_id_median_delta=median(d),faster_ids=sum(x<0 for x in d),
                newly_on_time=len(after-before),no_longer_on_time=len(before-after)))
    return dict(meta=meta,window=report['window'],ownership=owner,late=sorted(late),rates=rates,
                base_rates=RATES,extra=data(root,'bridge.json'),arms=summary),out

def spread(rows,key,d=2):
    values=[v[key] for v in rows if v['valid']]
    if not values:return '—'
    return f"{median(values):.{d}f} [{min(values):.{d}f}, {max(values):.{d}f}]"

def render(stats,t):
    from capacity_text import make
    files={k+'.csv':csv_bytes(rows) for k,rows in t.items()}
    files["summary.json"]=json_bytes(stats)
    files["REPORT.md"]=make(stats,t,spread).encode()
    return files

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag',nargs='?',help='private run tag; default reads the sanitized replay.zip')
    ap.add_argument('--write',action='store_true',help='export rebuilt tables')
    args=ap.parse_args()
    checks()
    with tempfile.TemporaryDirectory() as tmp:
        if args.tag:
            require(args.tag.isascii() and args.tag.isalnum(),"invalid tag")
            root=ROOT/'results'/args.tag
            out=ROOT/'tables'/args.tag
        else:
            for row in (ROOT/"public.sha256").read_text().splitlines():
                key,name=row.split("  ",1)
                target=(ROOT/name).resolve()
                require(ROOT in target.parents and digest(target)==key,"changed "+name)
            with zipfile.ZipFile(ROOT/'replay.zip') as z:
                for name in z.namelist():
                    p=(Path(tmp)/name).resolve()
                    require(Path(tmp).resolve() in p.parents and name.startswith(('logs/','results/')),
                            "unexpected ZIP path")
                z.extractall(tmp)
            root=Path(tmp)/'results'/'capacity'
            out=ROOT/'tables'
        stats,tables=collect(root)
        files=render(stats,tables)
        if args.write:out.mkdir(parents=True,exist_ok=True)
        for name,content in files.items():
            if args.write:(out/name).write_bytes(content)
            if args.tag or name in ('REPORT.md','summary.json','cells.csv','pairs.csv','self.csv','low_rates.csv'):
                require(content==(out/name).read_bytes(),"changed "+name)
        print(len(tables["cells"]),"cells;",len(tables["requests"]),"requests. Rebuilt from measurements.")
        for mode in MODES: print(mode,stats["arms"][mode]["capacity"])
        print("adaptive verified clips:",sum(c["confirmed_splits"] for c in tables["cells"]))
        print("late exclusions:",stats["late"])
if __name__=="__main__":main()

