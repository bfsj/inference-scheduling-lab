"""Audit several runs and recompute paired differences, never silently pool cards."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from slo_report import audit, data, diff_outputs, require

FIELDS = ("passed","goodput_rps","stalled","ttft_p95_ms","short_ttft_p95_ms","long_max_gap_p95_ms",
          "tpot_p95_ms","worst_ttft_ms","scheduled_pass","output_tps")


def spread(xs):
    return dict(n=len(xs),lo=min(xs),median=median(xs),hi=max(xs))


def identify(plan):
    return (plan["gpu"],plan["cpu"],plan["tp"],plan["route"],plan["stock"],
            plan["model_config"],plan["trace"],plan["versions"]["vllm"],
            plan["versions"]["torch"],plan["reps"],tuple(sorted(plan["source"].items())),
            plan.get("inputs","original"),plan.get("client_force_close",False),tuple(plan.get("affinity",[])),
            tuple(sorted(plan.get("env",{}).items())))


def aggregate(sources):
    """Pairs always come from one launch. Incomplete interrupted prefixes are opt-in."""
    cells, compared, bad, seen, session = defaultdict(list),defaultdict(list),[],set(),None
    for root,prefix in sources:
        report = audit(root,prefix)
        plan = data(root,"plan.json")
        if session is None:
            session = identify(plan)
        require(identify(plan)==session,"incompatible device / route / source / model / timing design")
        require(plan["start"] not in seen,"duplicate launch")
        seen.add(plan["start"])
        for q in plan["runs"]:
            tag = q["case"]
            if tag not in report["cells"]:
                bad.append(f"{root.name}/{tag}: unfinished")
                continue
            row = report["cells"][tag]
            if not row["valid_arrival"]:
                bad.append(f"{root.name}/{tag}: arrival threshold exceeded")
            cells[f"{q['rate']:g}-{q['mode']}"].append(dict(source=root.name,tag=tag,
                         prefix=prefix,valid=row["valid_arrival"],**{f:row[f] for f in FIELDS}))
        for pair,d in report["comparisons"].items():
            if d["valid_arrival"]:
                compared[pair.split("-",1)[1]].append(
                    dict(source=root.name,key=pair,prefix=prefix,same=d["outputs"]["same"],**d["delta"]))
    summary = {}
    for pair,rows in compared.items():
        summary[pair] = dict(pairs=rows,delta={k:spread([r[k] for r in rows]) for k in FIELDS},
                              same=sum(r["same"] for r in rows),sequences=len(rows)*64)
    return dict(device=session[0],tp=session[2],route=session[3],stock=session[4],cells=dict(cells),
                comparisons=summary,flags=bad)


def between(a,b,tag_a,tag_b,*,allow_hardware=False):
    """An explicit cross-process contrast. Positive means B exceeds A."""
    pa,pb = data(a,"plan.json"),data(b,"plan.json")
    for key in ("trace","cpu","model_config","versions","env"):
        require(pa[key]==pb[key],"inconsistent "+key)
    for key,default in (("inputs","original"),("client_force_close",False)):
        require(pa.get(key,default)==pb.get(key,default),"inconsistent "+key)
    if not allow_hardware:
        require(pa["gpu"]==pb["gpu"] and pa["tp"]==pb["tp"],"different hardware")
    qa,qb = (next(q for q in p["runs"] if q["case"]==name)
             for p,name in ((pa,tag_a),(pb,tag_b)))
    require(qa["rate"]==qb["rate"],"not the same arrival load")
    values = [audit(root)["cells"][tag] for root,tag in ((a,tag_a),(b,tag_b))]
    good = all(r["valid_arrival"] for r in values)
    return dict(left=[a.name,tag_a,pa["gpu"],pa["stock"],pa["route"]],
                right=[b.name,tag_b,pb["gpu"],pb["stock"],pb["route"]],
                valid_arrival=good,outputs=diff_outputs(data(a,tag_a+".json"),data(b,tag_b+".json")),
                delta={k:values[1][k]-values[0][k] for k in FIELDS} if good else None)


def stock_compare(a,b):
    """Descriptive contrasts for two independent uninstrumented vLLM launches."""
    plans = [data(root,"plan.json") for root in (a,b)]
    require(all(not p["cpu"] and p["stock"]=="native" for p in plans),
            "need two unmodified native service launches")
    require(plans[0]["start"]!=plans[1]["start"],"cannot compare a run to itself")
    for k in ("runs","trace","effective_sha","model_config","shape","env","affinity",
              "source","client_force_close","versions","python","inputs"):
        require(k in plans[0] and plans[0][k]==plans[1].get(k),"incompatible "+k)

    def fixed_args(p):
        # Device count and route flag are reported separately. Port and
        # verified model directory can vary from launch to launch.
        cmd = list(p["command"][3:])
        for key in ("--port","--tensor-parallel-size"):
            i = cmd.index(key)
            del cmd[i:i+2]
        return [v for v in cmd if v!="--disable-custom-all-reduce"]

    require(fixed_args(plans[0])==fixed_args(plans[1]),"different serving parameters")
    if plans[0]["route"]!=plans[1]["route"]:
        require(plans[0]["gpu"]==plans[1]["gpu"],"must change route on the same pair")
    results = [audit(root) for root in (a,b)]
    grouped = defaultdict(list)
    for trial in plans[0]["runs"]:
        tag = trial["case"]
        x,y = [r["cells"][tag] for r in results]
        good = x["valid_arrival"] and y["valid_arrival"]
        consistent = diff_outputs(data(a,tag+".json"),data(b,tag+".json"))
        def values(row,p):
            return dict(**{f:row[f] for f in FIELDS},
                        output_tps_per_gpu=row["output_tps"]/p["tp"],
                        goodput_per_gpu=row["goodput_rps"]/p["tp"])
        grouped[trial["rate"]].append(dict(case=tag,valid=good,same=consistent["same"],
                first_step_different=sum(f["first_step"]==1 for f in consistent["forks"]),
                a=values(x,plans[0]),b=values(y,plans[1])))
    per_rate = {}
    for rate,rows in grouped.items():
        summary = {}
        # Keep incomplete comparisons visible, but do not score those observations.
        for field in rows[0]["a"]:
            both = [r for r in rows if r["valid"]]
            if not both:
                continue
            left,right = [[r[side][field] for r in both] for side in ("a","b")]
            summary[field]=dict(a=spread(left),b=spread(right),
                            difference_of_medians=median(right)-median(left))
        per_rate[rate]=dict(rounds=rows,summary=summary)
    return dict(launches=[dict(name=root.name,gpu=p["group"],tp=p["tp"],route=p["route"])
                          for root,p in zip((a,b),plans)],rates=per_rate)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roots",nargs="*",type=Path)
    p.add_argument("--prefix",nargs="+",default=[],type=Path)
    p.add_argument("--between",nargs=4,metavar=("ROOT_A","TAG_A","ROOT_B","TAG_B"))
    p.add_argument("--stock-compare",type=Path,nargs=2,metavar=("ROOT_A","ROOT_B"))
    p.add_argument("--different-devices",action="store_true")
    p.add_argument("--json",action="store_true")
    a = p.parse_args()
    if a.stock_compare:
        print(json.dumps(stock_compare(*a.stock_compare),indent=2))
    elif a.between:
        first,ta,second,tb = a.between
        print(json.dumps(between(Path(first),Path(second),ta,tb,allow_hardware=a.different_devices),
                         indent=2))
    elif a.roots or a.prefix:
        r = aggregate([(root,False) for root in a.roots]+[(root,True) for root in a.prefix])
        if a.json:
            print(json.dumps(r,indent=2))
        else:
            print("Device",r["device"],"TP",r["tp"],"route",r["route"])
            print("Deltas, median [min, max]")
            for k,v in sorted(r["comparisons"].items()):
                print(k, "rounds",len(v["pairs"]),"matched",v["same"],"/",v["sequences"])
                for f,x in v["delta"].items():
                    print(f'  {f} {x["median"]:+.3f} [{x["lo"]:+.3f}, {x["hi"]:+.3f}]')
            if r["flags"]:
                print("Unscored:", *r["flags"],sep="\n")
    else:
        p.error("supply experiment directories")
