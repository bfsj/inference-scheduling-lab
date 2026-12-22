"""Build or audit ledgers for a local sessions.json and full service logs."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from explain_steps import run as explain
from nccl_report import audit_collectives
from slo_report import audit, data, diff_outputs, lines, require
from workloads import EXPANDED

METRICS = ("complete","valid_arrival","passed","scheduled_pass","stalled",
           "ttft_p95_ms","short_ttft_p95_ms","long_max_gap_p95_ms","tpot_p95_ms",
           "gap_p95_ms","worst_ttft_ms","goodput_rps","output_tps","elapsed_s",
           "lag_p95_ms","lag_max_ms","merged_events","merged_streams")
ENGINE = ("steps","work","max_tokens","net_saved","preemptions","matched_cache_count",
          "controller_sum_ms","upstream_sum_ms","controller_p95_us","engine_gap_p95_ms",
          "callback_span_s","callback_cpu_s")
EXTRA = ("mixed_with_input","full_with_input","pipeline_covered","exceeded_when_mixed")
DIFF = ("passed","scheduled_pass","stalled","goodput_rps","ttft_p95_ms","short_ttft_p95_ms",
        "long_max_gap_p95_ms","tpot_p95_ms","output_tps")
REPORTS = ("rounds","pairs","forks","inputs","windows")


def describe(root,prefix):
    p = data(root,"plan.json")
    result = audit(root,prefix)
    require(not p["cpu"],"CPU functional checks are separate")
    window = result["window"]
    if p.get("nccl_input"):
        link = p["nccl_input"]
        require(link not in ("",".","..") and Path(link).name==link,"invalid NCCL run reference")
        measurement = audit_collectives(root.parent/link)
        require(p["tp"]==2 and measurement["window"]["visible"]==window["visible"] and
                measurement["last"]<p["start"] and
                measurement["stats"]==data(root,"communication.json"),
                "the controller did not use the recorded calibration for this pair")
    stage = dict(run=root.name,partial=prefix,gpu=p["group"],tp=p["tp"],route=p["route"],
                 inputs=p.get("inputs","original"),stock=bool(p["stock"]),
                 fresh_connections=p.get("client_force_close",False))
    monitor = [r for r in lines(root,"monitor.jsonl") if r["phase"]=="run"]
    info = {} if p["stock"] else explain(root,prefix,summary=result)
    planned = p["runs"]
    completed = [q for q in planned if q["case"] in result["cells"]]
    traces, by_round = {},{}
    out = {name:[] for name in REPORTS}
    out["windows"].append(dict(stage,uuid=window["visible"],calibration=p.get("nccl_input"),
        expected=len(planned),done=len(completed),
        valid=sum(m["valid_arrival"] for m in result["cells"].values()),
        **{k:window[k] for k in ("baseline_s","baseline_samples","run_samples","max_sample_period_s")},
        source_sha=sha256(json.dumps(p["source"],sort_keys=True).encode()).hexdigest()))
    for i,q in enumerate(completed,1):
        tag = q["case"]
        row = result["cells"][tag]
        series = traces[tag] = data(root,tag+".json")
        eng = row.get("engine",{})
        ext = info.get(tag,{})
        fresh = ext.get("prefill",{})
        ids = {x["id"]:x for x in series}
        ctx = dict(stage,sequence=i,case=tag,round=q["round"],rate=q["rate"],arm=q["mode"])
        first, last = min(x["start"] for x in series),max(x["end"] for x in series)
        samples = [s for s in monitor if first<=s["t"]<=last]
        require(samples,"no NVML sampling in scored interval")
        stats = dict(ctx,**{k:row[k] for k in METRICS},
            first_only=row["failures"].get("first",0),gap_only=row["failures"].get("stall",0),
            both=row["failures"].get("both",0),**{k:eng.get(k) for k in ENGINE},
            split=fresh.get("split"),split_long_input=fresh.get("split_long_input"),
            **{k:ext.get(k) for k in EXTRA},
            changed_caps=ext.get("one_step_sensitivity",{}).get("changed_cap"),
            mean_load1=sum(s["load1"] for s in samples)/len(samples),
            mean_gpu_pct="/".join(f"{sum(s['cards'][c]['gpu'] for s in samples)/len(samples):.2f}"
                                  for c in p["group"].split(",")))
        require(sum(stats[k] for k in ("first_only","gap_only","both","passed"))==64,
                "incomplete SLO accounting")
        out["rounds"].append(stats)
        for rid in EXPANDED:
            r = ids[rid]
            item = fresh.get("long_input",{}).get(rid,{})
            parts = fresh.get("chunks",{}).get(rid,[])
            out["inputs"].append(dict(ctx,id=rid,input_length=r["input_tokens"],
                first_ms=r["events"][0][0],chunks="/".join(map(str,parts)),
                first_seq=item.get("first_seq"),cap=item.get("cap"),step_tokens=item.get("tokens"),
                peers="/".join(map(str,item.get("peers",[]))),callback_gap_ms=item.get("engine_gap_ms")))
        by_round.setdefault((q["mode"],q["rate"]),[]).append(tag)

    def contrast(kind,base,other,key):
        a,b = [result["cells"][tag] for tag in (base,other)]
        d = diff_outputs(traces[base],traces[other])
        valid = a["valid_arrival"] and b["valid_arrival"]
        pair = dict(stage,kind=kind,pair=key,base=base,other=other,valid=valid)
        out["pairs"].append(dict(pair,same=d["same"],total=d["pairs"],
                          **{"delta_"+f:b[f]-a[f] if valid else None for f in DIFF}))
        out["forks"].extend(dict(pair,**fork) for fork in d["forks"])
    for key in result["comparisons"]:
        rd,rate,arms = key.split("-",2)
        other,base = arms.split("-minus-")
        contrast("paired",f"{rd}-{rate}-{base}",f"{rd}-{rate}-{other}",key)
    for (mode,rate),cases in by_round.items():
        for a,b in zip(cases[::2],cases[1::2]):
            contrast("repeat",a,b,f"{b}-minus-{a}")
    return out


def render(rows):
    fp = StringIO()
    if not rows:
        return ""
    writer = csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k:f"{v:.6f}" if isinstance(v,float) else v for k,v in r.items()})
    return fp.getvalue()


def build(root):
    paths = data(root,"sessions.json")
    require(set(paths)=={"full","prefix"},"unexpected run manifest")
    unique = set()
    results = {k:[] for k in REPORTS}
    for prefix in (False,True):
        for name in paths["prefix" if prefix else "full"]:
            require(Path(name).name==name and name not in ("",".","..") and name not in unique,
                    "duplicate or invalid run name")
            unique.add(name)
            for k,rows in describe(root/name,prefix).items():
                results[k].extend(rows)
    return results


def verify(root,write=False):
    result = build(root)
    for name,rows in result.items():
        raw = render(rows)
        target = root/(name+".csv")
        if write:
            target.write_bytes(raw.encode())
        else:
            require(raw==target.read_text(encoding="utf8"),"stored "+name+" differs")
    return {name:len(rows) for name,rows in result.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path,help="full local run directory with sessions.json")
    parser.add_argument("--write",action="store_true",help="regenerate derived tables from raw data")
    args=parser.parse_args()
    print(verify(args.directory,args.write))
