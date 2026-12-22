"""Exercise the installed scheduler/allocator. The model here is a test double."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from scheduler_probe import (build, init_none_hash, sha256, get_request_block_hasher, Request,
                             RequestStatus, ModelRunnerOutput, SamplingParams, TRACE, vllm)
from latency_scheduler import AsyncBudgetScheduler, SyncBudgetScheduler
from runtime import save
from workloads import prepare

# Artificial timings for branch coverage. Never use these as model measurements.
PROFILE = {"envelope_ms":{1:8,16:10,64:15,128:23,256:32,512:50,960:80},
           "ar_tail_ms":{1:1,16:2,128:4,960:6}}


def exercise(model, root, asynchronous):
    root.mkdir()
    control = root/"control.json"
    os.environ["SLO_CONTROL"] = str(control)
    s = build(model,2048,AsyncBudgetScheduler if asynchronous else SyncBudgetScheduler,
              asynchronous=asynchronous)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16,sha256)
    refs = {}
    tests = {}
    def switch(name,mode):
        if s.get_num_unfinished_requests() or s.kv_cache_manager.usage or s._active or s._last or s._arrivals:
            raise AssertionError("scheduler or block references leaked")
        if not s.reset_prefix_cache():
            raise AssertionError("cannot reset prefix cache")
        save(control,dict(case=name,mode=mode,profile=PROFILE))

    def submit(name,tokens,limit=8):
        req = Request(name,list(tokens),SamplingParams(max_tokens=limit,temperature=0,ignore_eos=True),
                      None,block_hasher=hasher)
        refs[name] = req
        s.add_request(req)

    def issue():
        out = s.schedule()
        counts = dict(out.num_scheduled_tokens)
        if s.max_num_scheduled_tokens != 2048 or s.scheduler_config.long_prefill_token_threshold:
            raise AssertionError("config not restored")
        ids = list(counts)
        emitted = [[] if refs[k].is_prefill_chunk else [20] for k in ids]
        return out, ModelRunnerOutput(ids,{k:i for i,k in enumerate(ids)},emitted)

    def step():
        out, result = issue()
        s.update_from_output(out,result)
        return dict(out.num_scheduled_tokens)

    def abort():
        s.finish_requests(list(s.requests),RequestStatus.FINISHED_ABORTED)

    for mode, expected in (("native",355),("fixed128",127),("fixed1024",355),
                           ("adaptive",355),("delay",127),("comm",95),
                           ("mixed512",355),("balanced",127),("balanced_comm",95),("shadow",355),
                           ("stepaware",127),("stepfit",127)):
        switch("mix-"+mode,mode)
        submit("stream",[77]*19)
        step()
        submit("incoming",[88]*355)
        first = step()
        if first != {"stream":1,"incoming":expected}:
            raise AssertionError((mode,first,expected))
        tests[mode] = first
        abort()
    # Use an explicit 768 fit profile. This is a scheduling check, not a timer.
    for trial in ("cached","partial","full"):
        tag = "stepaware-"+trial
        switch(tag,"stepaware")
        save(control,dict(case=tag,mode="stepaware",profile=dict(
            envelope_ms={n:32+n*.02 for n in PROFILE["envelope_ms"]},ar_tail_ms={})))
        if trial=="cached":
            submit("seed",[99]*355)
            step()
            abort()
        count = 16 if trial=="full" else 9
        for i in range(count):
            submit(f"s{i}",[20+i]*19)
        step()
        prompt = [99]*352+[44]*535 if trial=="cached" else [51]*887
        submit("target",prompt)
        a = issue()
        z = s._active[id(a[0])]["plan"]
        first = a[0].num_scheduled_tokens.get("target",0)
        s.update_from_output(*a)
        if trial=="cached":
            if (first,z["remaining"],z["cap"],z["reason"]) != (535,535,544,"finish"):
                raise AssertionError(z)
        elif trial=="partial":
            b = issue()
            follow = s._active[id(b[0])]["plan"]
            if (first,z["remaining"],follow["remaining"],b[0].num_scheduled_tokens["target"]) != (503,887,384,384):
                raise AssertionError((z,follow))
            s.update_from_output(*b)
        elif first or z["head_id"] is not None:
            raise AssertionError(z)
        tests[tag] = dict(first=first,remaining=z["remaining"],cap=z["cap"],reason=z["reason"])
        abort()
    switch("many","adaptive")
    for i in range(16):
        submit(f"n{i}",[i+40]*355)
    first = step()
    if len(first) != 16 or set(first.values()) != {128}:
        raise AssertionError(first)
    tests["adaptive16"] = first
    abort()
    switch("protect","delay")
    submit("live",[77]*19)
    step()
    submit("late",[50]*355)
    s._last["live"] = perf_counter()-.096
    protected = step()
    s._last["live"] = perf_counter()-.096
    s._arrivals["late"] = perf_counter()-.220
    aged = step()
    if protected != {"live":1} or aged != {"live":1,"late":64}:
        raise AssertionError((protected,aged))
    tests.update(protected=protected,aged=aged)
    abort()
    switch("prefix","delay")
    submit("seed",[99]*355)
    step()
    abort()
    submit("sibling",[99]*352+[100,101,102])
    cached = 355-step()["sibling"]
    if cached != 352:
        raise AssertionError(cached)
    tests["cached"] = cached
    abort()
    if asynchronous:
        switch("pipe","delay")
        submit("live",[45]*19)
        a = issue()
        submit("long",[83]*355)
        b = issue()
        if b[0].num_scheduled_tokens.get("live") != 1 or len(s._active) != 2:
            raise AssertionError("async stream dropped")
        s.update_from_output(*a)
        s.finish_requests(["long"],RequestStatus.FINISHED_ABORTED)
        s.update_from_output(*b)
        tests["pipeline"] = dict(b[0].num_scheduled_tokens)
        abort()
        switch("covered","balanced")
        submit("busy",[90]*19)
        a = issue()
        s._last["busy"] = perf_counter()-.096
        submit("next",[91]*355)
        b = issue()
        if not s._active[id(b[0])]["plan"]["covered"] or b[0].num_scheduled_tokens != {
                "busy":1,"next":127}:
            raise AssertionError("in-flight output charged twice")
        s.update_from_output(*a)
        s.finish_requests(["next"],RequestStatus.FINISHED_ABORTED)
        s.update_from_output(*b)
        tests["covered"] = dict(b[0].num_scheduled_tokens)
        abort()
    trace = json.loads(TRACE.read_bytes())["requests"]
    for mode in ("native","fixed128","fixed1024","adaptive","delay","comm","mixed512","balanced","balanced_comm","shadow","stepaware","stepfit"):
        switch("trace-"+mode,mode)
        for r in trace:
            submit(str(r["id"]),r["token_ids"],r["max_tokens"])
        n = tokens = 0
        while s.get_num_unfinished_requests():
            batch = step()
            n += 1
            tokens += sum(batch.values())
            if n > 4096:
                raise AssertionError("deadlock")
        if any(refs[str(r["id"])].num_output_tokens != r["max_tokens"] for r in trace):
            raise AssertionError("incomplete trace")
        tests["trace-"+mode] = dict(steps=n, scheduled=tokens,
                                    requests=len(trace),mock_outputs=sum(r["max_tokens"] for r in trace))
    if tests["trace-shadow"]!=tests["trace-native"]:
        raise AssertionError("observing the full queue changed its schedule")
    switch("done","native")
    s._steps.close()
    return tests


def insertion(model,root,profile,asynchronous):
    """Drive the real scheduler at fixed steps. No weights, no timing claims."""
    root.mkdir()
    control = root/"control.json"
    os.environ["SLO_CONTROL"] = str(control)
    s = build(model,2048,AsyncBudgetScheduler if asynchronous else SyncBudgetScheduler,
              asynchronous=asynchronous)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16,sha256)
    results = {}
    def submit(key,ids,limit):
        s.add_request(Request(key,ids,SamplingParams(max_tokens=limit,temperature=0,ignore_eos=True),
                              None,block_hasher=hasher))
    active = {f"stream{i}":1 for i in range(9)}
    for mode in ("native","shadow","mixed512","balanced","adaptive","fixed128","fixed1024","delay","stepaware","stepfit"):
        for name in ("original","long-input","finish-input","boundary-input"):
            if not s.reset_prefix_cache() or s.kv_cache_manager.usage:
                raise AssertionError("dirty prefix cache")
            prompt = prepare(name)["requests"][4]["token_ids"]
            tag = f"{mode}-{len(prompt)}"
            save(control,dict(case=tag,mode=mode,profile=profile))
            # The fake clock controls eligibility and aging only. A single
            # outstanding batch completes before we ask for the next one.
            steps = []
            with patch("latency_scheduler.perf_counter",return_value=0.) as clock:
                for i,key in enumerate(active):
                    submit(key,[400+i]*19,64)
                for i in range(60):
                    if i==6:
                        submit("incoming",prompt,8)
                    out = s.schedule()
                    counts = dict(out.num_scheduled_tokens)
                    keys = list(counts)
                    emitted = [[] if s.requests[k].is_prefill_chunk else [20] for k in keys]
                    if i>=6:
                        if {k:n for k,n in counts.items() if k!="incoming"}!=active:
                            raise AssertionError("existing stream was skipped")
                        steps.append(counts.get("incoming",0))
                    clock.return_value += .020
                    s.update_from_output(out,ModelRunnerOutput(keys,{k:j for j,k in enumerate(keys)},emitted))
                    if i>=6 and s.requests["incoming"].num_output_tokens:
                        break
            if sum(steps)!=len(prompt):
                raise AssertionError((tag,steps))
            if mode == "mixed512" and steps != {887:[503,384],635:[503,132],551:[503,48],355:[355]}[len(prompt)]:
                raise AssertionError((tag,steps))
            s.finish_requests(list(s.requests),RequestStatus.FINISHED_ABORTED)
            if s.get_num_unfinished_requests() or s.kv_cache_manager.usage or s._active:
                raise AssertionError("cancel left active references")
            results[tag] = steps
    s._steps.close()
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--insertion",type=Path,help="use a saved service profile for the nine-stream test")
    a = p.parse_args()
    with TemporaryDirectory() as tmp:
        profile = json.loads(a.insertion.read_bytes()) if a.insertion else PROFILE
        results = dict(version=vllm.__version__,mode="mock_model_output",profile=profile)
        if a.insertion:
            results.update(mock_step_ms=20,existing=9,insert_after=6)
        for asynchronous in (False,True):
            mode = "async" if asynchronous else "sync"
            if a.insertion:
                results[mode] = insertion(a.model,Path(tmp)/mode,profile,asynchronous)
            else:
                results[mode] = exercise(a.model,Path(tmp)/mode,asynchronous)
            print(mode,results[mode])
        save(a.output,results)
