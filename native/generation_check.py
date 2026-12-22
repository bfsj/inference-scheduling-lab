"""Relate first token disagreements to the *recorded* batch work, not logits.

Every compared request has the same prompt and the same sampled history up to
its first unequal token. An equal signature below means only the same visible
logical work. The trace does not expose CUDA launch shapes, K/V or logit gaps.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from report import token_ids
from slo_report import audit, data, lines, require


def histories(steps, cell, rows):
    """Save the schedule of a request through each of its output IDs.

    The signature includes positions and chunk lengths for the entire batch,
    independent of the scheduler dictionary's iteration order. Partial
    prefill pieces before the first emission must stay in the history.
    """
    cache = cell["engine"]["work_by_request"]
    require(not cell["engine"]["preemptions"],"cannot infer positions across preemption")
    require(all(r["net"]==r["reported"] for r in cache.values()),"cache accounting mismatch")
    pos = {k:v["net"] for k,v in cache.items()}
    history = {k:[] for k in cache}
    emits = {k:[] for k in cache}

    def rid(name):
        return int(name.split("-req-")[1].split("-")[0])

    for s in steps:
        work = {rid(k):n for k,n in s["work"].items()}
        require(len(work)==len(s["work"]) and sum(work.values())==s["tokens"],"bad batch")
        batch = tuple(sorted((k,pos[k],n) for k,n in work.items()))
        for k,n in work.items():
            history[k].append(batch)
            pos[k] += n
        for k in map(rid,s["emitted"]):
            require(k in work,"emission without work")
            emits[k].append((len(history[k]),pos[k]))
    result = {}
    for r in rows:
        k = r["id"]
        ids = token_ids(r)
        require([p for _,p in emits[k]]==list(range(r["input_tokens"],r["input_tokens"]+len(ids)))
                and [i for i,_ in emits[k]]==list(range(len(history[k])-len(ids)+1,len(history[k])+1)),
                "need greedy one-token callbacks with consistent logical offsets")
        require(emits[k][-1][0]==len(history[k]),"extra scheduled work")
        result[k] = dict(ids=ids,prompt=r["input_tokens"],saved=cache[k]["net"],
                         batches=history[k],first=emits[k][0][0])
    return result


def contrast(left,right):
    require(set(left)==set(right),"missing request")
    pairs = []
    for k,a in left.items():
        b = right[k]
        n = len(a["ids"])
        require(n==len(b["ids"]) and a["prompt"]==b["prompt"],"different lengths")
        fork = next((i+1 for i in range(n) if a["ids"][i]!=b["ids"][i]),None)
        until = fork or n
        x,y = [r["batches"][:r["first"]+until-1] for r in (a,b)]
        def sizes(h):
            return [sum(t for _,_,t in batch) for batch in h]
        u,v = sizes(x),sizes(y)
        mismatch = next((i for i in range(max(len(u),len(v)))
                         if i>=min(len(u),len(v)) or u[i]!=v[i]),None)
        pairs.append(dict(id=k,prompt=a["prompt"],length=n,fork=fork,
                          fork_ids=[a["ids"][until-1],b["ids"][until-1]] if fork else [],
                          same_hit=a["saved"]==b["saved"],same_grid=u==v,
                          last_tokens=[u[-1],v[-1]],
                          first_size_difference=None if mismatch is None else mismatch+1,
                          different_sizes=[] if mismatch is None else
                              [h[mismatch] if mismatch<len(h) else None for h in (u,v)],
                          same_work=x==y,same_last=x[-1]==y[-1],
                          same_last_members=[r[0] for r in x[-1]]==[r[0] for r in y[-1]],
                          prefill_chunks=[a["first"],b["first"]]))
    return pairs


def describe(pairs):
    forks = [r for r in pairs if r["fork"] is not None]
    indexes = [r["fork"] for r in forks]
    def group(key):
        return {k:dict(pairs=sum(r[key]==k for r in pairs),forks=sum(r[key]==k for r in forks))
                for k in sorted(set(r[key] for r in pairs))}
    return dict(pairs=len(pairs),same=len(pairs)-len(forks),first_disagreements=indexes.count(1),
                first_fork_median=median(indexes) if forks else None,
                same_hit=sum(r["same_hit"] for r in pairs),
                same_last=sum(r["same_last"] for r in pairs),
                same_grid=sum(r["same_grid"] for r in pairs),
                same_work=sum(r["same_work"] for r in pairs),
                forks_same_last=sum(r["same_last"] for r in forks),
                forks_same_grid=sum(r["same_grid"] for r in forks),
                forks_same_work=sum(r["same_work"] for r in forks),
                by_prompt=group("prompt"),by_length=group("length"))


def compare(root,rate=48,base="native",other="balanced",prefix=False,details=False):
    report = audit(root,prefix)
    require(not report["stock"] and base!=other,"need two arms with scheduler logs")
    groups = {base:{},other:{}}
    for run in data(root,"plan.json")["runs"]:
        if run["case"] in report["cells"] and run["rate"]==rate and run["mode"] in groups:
            groups[run["mode"]][run["round"]] = run["case"]
    a,b = [groups[k] for k in (base,other)]
    common = sorted(a.keys() & b.keys())
    require(common,"no paired trials")
    tags = {g[i] for g in (a,b) for i in common}
    batches = defaultdict(list)
    for s in lines(root,"steps.jsonl"):
        if s["case"] in tags and s["kind"]=="step" and any("-req-" in k for k in s["work"]):
            batches[s["case"]].append(s)
    traces = {k:histories(batches[k],report["cells"][k],data(root,k+".json")) for k in tags}
    out = dict(rate=rate,rounds=common,
               late=sorted(k for k in tags if not report["cells"][k]["valid_arrival"]))
    for title,cases in (("paired",[(a[i],b[i]) for i in common]),
                        ("repeat_"+base,[(a[i],a[j]) for i,j in zip(common[::2],common[1::2])]),
                        ("repeat_"+other,[(b[i],b[j]) for i,j in zip(common[::2],common[1::2])])):
        pairs = [dict(r,base=x,other=y) for x,y in cases for r in contrast(traces[x],traces[y])]
        out[title] = describe(pairs)
        if details:
            out[title]["requests"] = pairs
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--rate",type=float,default=48)
    parser.add_argument("--base",default="native")
    parser.add_argument("--other",default="balanced")
    parser.add_argument("--prefix",action="store_true")
    parser.add_argument("--details",action="store_true",help="include individual request IDs")
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)),indent=2))
