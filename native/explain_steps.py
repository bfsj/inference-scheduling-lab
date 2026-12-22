"""Connect the two clocks without attributing a client stall to a kernel."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from budget import DYNAMIC, Budget
from report import p95
from slo_report import audit, data, lines, require
from workloads import EXPANDED


def stall_events(steps, rows):
    """Match both ends of each gap by request and emitted token index.

    Only compare two consecutive single-ID events from two consecutive
    callbacks. Report all exclusions, even if one crosses the SLO threshold.
    The difference of the two intervals is NOT an absolute network latency.
    """
    history = defaultdict(list)
    sampled, inputs = set(), {}
    for step in steps:
        if step["kind"] != "step" or not any("-req-" in k for k in step["work"]):
            continue
        require(not step.get("preemptions"), "cannot classify recomputation after preemption")
        inputs[step["seq"]] = sum(n for k,n in step["work"].items() if k not in sampled)
        for key in step["emitted"]:
            history[int(key.split("-req-")[1].split("-")[0])].append(step)
        sampled.update(step["emitted"])
    counts, flagged = Counter(), []
    for row in rows:
        times = history[row["id"]]
        end, prior = 0, None
        for at, tokens in row["events"]:
            end += len(tokens)
            require(0 < len(tokens) and end <= len(times), "missing emitted token")
            now = times[end-1]
            if prior is not None:
                prev, before, size = prior
                gap = at-before
                counts["all"] += 1
                counts["sse_over"] += int(gap>100)
                if size != 1 or len(tokens) != 1 or prev["seq"]+1 != now["seq"]:
                    counts["excluded"] += 1
                    counts["excluded_over"] += int(gap>100)
                else:
                    dt = (now["t"]-prev["t"])*1000
                    require(dt >= 0, "engine clock moved backwards")
                    kind = "with_input" if inputs[now["seq"]] else "decode"
                    counts[kind] += 1
                    if dt>100 or gap>100:
                        flag = "both" if min(gap,dt)>100 else "sse" if gap>100 else "engine"
                        counts[kind+"_"+flag] += 1
                        flagged.append(dict(id=row["id"], before=prev["seq"], after=now["seq"],
                            output_index=end, input_tokens=inputs[now["seq"]], exceeds=flag,
                            sse_ms=gap, callback_ms=dt,
                            delivery_change_ms=gap-dt,
                            before_to_client_ms=(row["start"]-prev["t"])*1000+before,
                            after_to_client_ms=(row["start"]-now["t"])*1000+at))
            prior = now, at, len(tokens)
        require(end==len(times), "incomplete token history")
    require(counts["all"]==counts["excluded"]+counts["decode"]+counts["with_input"],
            "missing gap")
    return dict(counts=dict(counts),events=sorted(flagged,key=lambda e:(e["after"],e["id"])))


def gaps(root, case, prefix=False):
    summary = audit(root,prefix)
    require(not summary["stock"] and case in summary["cells"], "need an audited instrumented case")
    records = [s for s in lines(root,"steps.jsonl") if s["case"]==case]
    return dict(case=case,valid_arrival=summary["cells"][case]["valid_arrival"],
                **stall_events(records,data(root,case+".json")))


def forecast(root, prefix=False):
    """Check risk estimates on the same mixed callbacks, not different replays.

    The engine's *actual* step size is known only afterwards. This diagnoses
    the cost curve; it is not a replay of hypothetical future batches.
    """
    report = audit(root,prefix)
    require(not report["stock"], "no steps in stock launch")
    profile = data(root,"profile.json")
    base = Budget(profile,"balanced")
    comm = Budget(profile,"balanced_comm") if profile["ar_tail_ms"] else None
    batches = defaultdict(list)
    for s in lines(root,"steps.jsonl"):
        if s["kind"]=="step" and "-req-" in next(iter(s["work"])):
            batches[s["case"]].append(s)
    observations = defaultdict(list)
    excluded = []
    for tag,cell in report["cells"].items():
        mode = tag.rsplit("-",1)[-1]
        if mode not in ("shadow","balanced","balanced_comm"):
            continue
        if not cell["valid_arrival"]:
            excluded.append(tag)
            continue
        require(not cell["engine"]["preemptions"], "recomputation not classified")
        prev, sampled = None, set()
        for s in batches[tag]:
            z = s["plan"]
            has_input = any(k not in sampled for k in s["work"])
            if (prev and has_input and z["decodes"] and z["covered"]
                    and set(prev["emitted"]).intersection(s["emitted"])):
                require(s["seq"]==prev["seq"]+1 and s["t"]>=prev["t"],
                        "missing consecutive engine callbacks")
                n = s["tokens"]
                entry = dict(case=tag,seq=s["seq"],actual_tokens=n,window=z["window_ms"],
                    callback_ms=1000*(s["t"]-prev["t"]),dispatch_ms=s["total_ms"],
                    base=base.estimate(n)[0])
                if comm:
                    entry["plus_margin"] = comm.estimate(n)[0]
                observations[mode].append(entry)
            sampled.update(s["emitted"])
            prev = s

    def summarize(rows):
        def med(k):
            return median(r[k] for r in rows)
        result = dict(n=len(rows),median_tokens=med("actual_tokens"),budget_ms=med("window"),
                      callback_ms=med("callback_ms"),schedule_to_update_ms=med("dispatch_ms"),
                      over_budget=sum(r["callback_ms"]>r["window"] for r in rows))
        for k in (("base","plus_margin") if comm else ("base",)):
            error = [abs(r[k]-r["callback_ms"]) for r in rows]
            result[k] = dict(prediction_ms=med(k),absolute_error_ms=median(error),
                             absolute_error_p95_ms=p95(error),
                             observed_larger=sum(r["callback_ms"]>r[k] for r in rows))
        return result
    out = {}
    for mode,items in observations.items():
        separate = defaultdict(list)
        for r in items:
            separate[r["case"]].append(r)
        out[mode] = dict(combined=summarize(items),
                         cells={k:summarize(group) for k,group in separate.items()})
    return dict(arms=out,excluded_by_arrival=excluded)


def prefill_steps(work):
    """Count real chunks until a request emits, including the final chunk.

    Pair the start of each of the eight originally longest inputs with peers
    emitting both immediately before and in that step. These are engine
    callback gaps. The cohort is allowed to change across launches.
    """
    beginning, chunks, done = {},defaultdict(list),set()
    previous = None
    for s in work:
        for key,n in s["work"].items():
            if key in done:
                continue
            rid = int(key.split("-req-")[1].split("-")[0])
            chunks[rid].append(n)
            if rid not in EXPANDED or rid in beginning:
                continue
            peers = sorted(set(previous["emitted"]).intersection(s["emitted"])) if previous else []
            gap = 1000*(s["t"]-previous["t"]) if peers else None
            beginning[rid] = dict(first_seq=s["seq"],cap=s["cap"],tokens=s["tokens"],
                peers=sorted(int(k.split("-req-")[1].split("-")[0]) for k in peers),
                engine_gap_ms=gap)
        done.update(s["emitted"])
        previous = s
    return dict(chunks=dict(chunks),split=sum(len(v)>1 for v in chunks.values()),
                split_long_input=sum(len(chunks[k])>1 for k in beginning),long_input=beginning)


def explain(rows, steps, mode, limit, profile):
    ids = {r["id"] for r in rows}
    timings = defaultdict(list)
    seen = set()
    for s in steps:
        for key in s["emitted"]:
            if "-req-" not in key:
                continue
            k = int(key.split("-req-")[1].split("-")[0])
            require(k in ids,"unknown stream")
            timings[k].append(s)
            seen.add(key)
    require(len(seen)==len(rows),"ambiguous request mapping")
    peak = []
    for row in rows:
        history = timings[row["id"]]
        total = 0
        first_ts = row["events"][0][0]
        start = row["start"]
        before = None
        candidates = []
        for at, tokens in row["events"]:
            total += len(tokens)
            item = history[total-1]  # compare the last ID in each nonempty SSE message
            if before is not None:
                old_at, old = before
                candidates.append(dict(id=row["id"],start=start+old_at/1000,end=start+at/1000,
                    sse_ms=at-old_at,callback_ms=(item["t"]-old["t"])*1000,
                    first_ms=first_ts,merged=len(tokens)>1,prev_step=old["seq"],
                    next_step=item["seq"],tokens_in_next_step=item["tokens"]))
            before = at,item
        require(total==len(history),"event boundaries do not match engine callbacks")
        peak.append(max(candidates,key=lambda event:event["sse_ms"]))
    work = [s for s in steps if seen.intersection(s["work"])]
    info = dict(steps=len(work),work_tokens=sum(s["tokens"] for s in work),
                prefill=prefill_steps(work),
                steps_with_multiple_input_tokens=sum(max(s["work"].values())>1 for s in work),
                full_steps=sum(s["tokens"]==s["cap"] for s in work),
                # The cap could have been exactly filled even with no work left over.
                sse_stalls=sum(event["sse_ms"]>100 for event in peak),
                callback_over_100_at_peak=sum(event["callback_ms"]>100 for event in peak),
                worst=sorted(peak,key=lambda x:-x["sse_ms"])[:5])
    if mode in DYNAMIC:
        mixed = [s for s in work if s["plan"]["decodes"] and s["plan"]["age_ms"] is not None]
        with_input = [s for s in mixed if max(s["work"].values())>1]
        info.update(protection_opportunities=len(mixed),mixed_with_input=len(with_input),
            full_with_input=sum(s["tokens"]==s["cap"] for s in with_input),
            pipeline_covered=sum(s["plan"].get("covered",False) for s in mixed),
            reasons=dict(Counter(
            s["plan"]["reason"] for s in mixed)),full_when_mixed=sum(s["tokens"]==s["cap"] for s in mixed),
            aged_with_input=sum(s["plan"]["reason"]=="aged" and max(s["work"].values())>1 for s in mixed))
        if mode=="shadow":
            info["exceeded_proposed_cap"] = sum(s["tokens"]>s["plan"]["cap"] for s in work)
            info["exceeded_when_mixed"] = sum(s["tokens"]>s["plan"]["cap"] for s in with_input)
        if profile.get("ar_tail_ms") and mode not in ("mixed512","stepaware","stepfit"):
            peer = {"delay":"comm","comm":"delay","balanced":"balanced_comm",
                    "balanced_comm":"balanced","shadow":"balanced_comm"}[mode]
            alternative = Budget(profile,peer)
            changed = clipped = 0
            for s in mixed:
                z = s["plan"]
                choice = alternative.choose(limit,z["decodes"],z["gap_ms"],z["age_ms"],z["pending_ms"],
                                             z.get("covered",False))
                changed += choice.cap!=z["cap"]
                clipped += choice.cap < s["tokens"]
            info["one_step_sensitivity"] = dict(changed_cap=changed,smaller_than_actual=clipped)
            if mixed:
                ceilings = Counter(s["plan"]["cap"] for s in mixed)
                candidates = {}
                for n in sorted(ceilings):
                    observed = [s["plan"]["window_ms"] for s in mixed if s["plan"]["cap"]==n]
                    both = {m:Budget(profile,m).estimate(n)[0] for m in (mode,peer)}
                    candidates[n] = dict(occurrences=len(observed),budget_min_ms=min(observed),
                                         budget_max_ms=max(observed),predicted_ms=both)
                info["one_step_sensitivity"].update(proposals=candidates,
                                                   max_scheduled=max(s["tokens"] for s in mixed))
        for pending in (False,True):
            part = [s for s in work if bool(s["pending"])==pending and max(s["work"].values())>1]
            if part:
                info["with_pending" if pending else "no_pending"] = dict(
                    n=len(part),predicted_p95_ms=p95(s["predicted_ms"] for s in part),
                    schedule_to_update_p95_ms=p95(s["total_ms"] for s in part),
                    abs_error_p95_ms=p95(abs(s["predicted_ms"]-s["total_ms"]) for s in part))
    return info


def run(root,prefix=False,*,summary=None):
    if summary is None:
        summary = audit(root,prefix)
    require(not summary["stock"],"no scheduler timeline in the uninstrumented server")
    plan = data(root,"plan.json")
    profile = data(root,"profile.json") if set(plan["arms"]).intersection(DYNAMIC) else {}
    grouped = defaultdict(list)
    for s in lines(root,"steps.jsonl"):
        if s["kind"]=="step":
            grouped[s["case"]].append(s)
    return {q["case"]:explain(data(root,q["case"]+".json"),grouped[q["case"]],q["mode"],
                              summary["init"]["limit"],profile)
            for q in plan["runs"] if q["case"] in summary["cells"]}


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--prefix",action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--gaps",metavar="CASE",help="align client and engine intervals over 100 ms")
    group.add_argument("--forecast",action="store_true",help="evaluate timing estimates on mixed callbacks")
    a = p.parse_args()
    if a.gaps:
        result = gaps(a.root,a.gaps,a.prefix)
    else:
        result = (forecast if a.forecast else run)(a.root,a.prefix)
    print(json.dumps(result,indent=2))
