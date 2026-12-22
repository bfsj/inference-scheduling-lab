"""Descriptive interference on the same request IDs, from existing HTTP logs.

Match at the start of a prefill, not by token position or clock time. Keep
only old long answers that emitted in the previous step AND every step until
the arrival's first output, with unmerged SSE events throughout that span.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from ledger import render
from report import token_ids
from slo_report import audit, data, lines, require
from workloads import EXPANDED


def request_id(key):
    return int(key.split("-req-",1)[1].split("-",1)[0])


def observations(records, rows):
    by = {r["id"]:r for r in rows}
    old = {i for i,r in by.items() if len(token_ids(r))==128}
    times = {}
    for i in old:
        times[i] = [t if len(tokens)==1 else None
                    for t,tokens in by[i]["events"] for _ in tokens]
    counts = Counter()
    entered = {}
    completed = {}
    stamps = []
    for step in records:
        j = len(stamps)
        for key in step["work"]:
            i = request_id(key)
            if i in EXPANDED:
                entered.setdefault(i,j)
        current = {}
        for key in step["emitted"]:
            i = request_id(key)
            if i in entered:
                completed.setdefault(i,j)
            if i in old:
                current[i]=(counts[i]+1,times[i][counts[i]])
            counts[i]+=1
        stamps.append(current)
    require(set(entered)==set(completed),"incomplete arrivals")
    result = {}
    for i,start in entered.items():
        end = completed[i]
        event = dict(first_ms=by[i]["events"][0][0],start_seq=records[start]["seq"],
                     end_seq=records[end]["seq"],active={},merged=[])
        result[i]=event
        if start==0:
            continue
        span=stamps[start-1:end+1]
        for peer in sorted(set.intersection(*(set(s) for s in span))-{i}):
            positions,ts=zip(*(s[peer] for s in span))
            if None in ts:
                event["merged"].append(peer)
                continue
            require(all(b-a==1 for a,b in zip(positions,positions[1:])),"missing callback")
            gaps = [b-a for a,b in zip(ts,ts[1:])]
            event["active"][peer] = dict(max_ms=max(gaps),first_ms=gaps[0],
                                           start_pos=positions[0],end_pos=positions[-1])
    return result


def compare(root,prefix=False,base="native",other="balanced"):
    report = audit(root,prefix)
    require(not report["stock"] and not report["cpu"],"need real GPU callbacks")
    records=defaultdict(list)
    for s in lines(root,"steps.jsonl"):
        if s["kind"]=="step" and any("-req-" in key for key in s["work"]):
            records[s["case"]].append(s)
    result = []
    for tag in report["cells"]:
        rd,rate,mode=tag.split("-")
        if mode!=base:
            continue
        alt=f"{rd}-{rate}-{other}"
        if alt not in report["cells"]:
            continue
        valid=all(report["cells"][k]["valid_arrival"] for k in [tag,alt])
        a,b=[observations(records[k],data(root,k+".json")) for k in (tag,alt)]
        for i in EXPANDED:
            x,y = a[i],b[i]
            common=sorted(set(x["active"]) & set(y["active"]))
            fmt=lambda keys:"/".join(str(k) for k in sorted(keys))
            diff=[y["active"][j]["max_ms"]-x["active"][j]["max_ms"] for j in common]
            result.append(dict(run=root.name,partial=prefix,valid=valid,rate=rate,round=rd,
                base=base,other=other,arrival=i,base_seq=x["start_seq"],other_seq=y["start_seq"],
                base_steps=x["end_seq"]-x["start_seq"]+1,other_steps=y["end_seq"]-y["start_seq"]+1,
                base_eligible=fmt(x["active"]),other_eligible=fmt(y["active"]),common=fmt(common),
                base_merged=fmt(x["merged"]),other_merged=fmt(y["merged"]),
                base_first_ms=x["first_ms"],other_first_ms=y["first_ms"],
                delta_first_ms=y["first_ms"]-x["first_ms"] if valid else None,
                common_count=len(common),delta_old_peak_median_ms=median(diff) if diff and valid else None))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--prefix",action="store_true")
    p.add_argument("--base",default="native")
    p.add_argument("--other",default="balanced")
    a=p.parse_args()
    print(render(compare(a.root,a.prefix,a.base,a.other)),end="")
