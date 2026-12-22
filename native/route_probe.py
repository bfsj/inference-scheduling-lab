"""Separate instrumented vLLM TP=2 call. Never include this run in SLO numbers.

Use --profiler torch for rank-local device kernel traces. For Nsight Systems,
wrap the process tree in nsys profile and use --profiler cuda.
"""
import argparse
import asyncio
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import time

from runtime import complete, free_port, metadata, save
from slo_bench import engine, engine_args


def parse_torch_trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path,"rt",encoding="utf8") as f:
        trace = json.load(f)
    kernels = [r for r in trace["traceEvents"] if r.get("cat")=="kernel" and "dur" in r]
    if not kernels:
        raise ValueError(f"no CUDA kernels in {path.name}")
    def category(name):
        clean = name.lower().replace("_","")
        if "nccl" in clean:
            for key in ("allreduce","allgather","reducescatter","broadcast","sendrecv"):
                if key in clean:
                    return "nccl_"+key
            return "nccl_other"
        if "allreduce" in clean:
            return "other_allreduce"
        return "other"
    groups = Counter()
    times = Counter()
    names = Counter()
    for k in kernels:
        kind = category(k["name"])
        groups[kind] += 1
        times[kind] += k["dur"]
        if kind!="other":
            names[k["name"]] += 1
    return dict(file=path.name,counts=dict(groups),sum_kernel_us=dict(times),names=dict(names),
                span_us=max(r["ts"]+r["dur"] for r in kernels)-min(r["ts"] for r in kernels))


async def measure(a,url):
    import aiohttp
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=200)) as session:
        q = dict(id=0,token_ids=[45]*128,max_tokens=4)
        for i in range(2):
            await complete(session,url,q,time.perf_counter(),dict(cache_salt=f"pre{i}"))
        async with session.post(url+"/start_profile",json={}) as resp:
            resp.raise_for_status()
        try:
            result = await complete(session,url,q,time.perf_counter(),dict(cache_salt="observed"))
        finally:
            async with session.post(url+"/stop_profile") as resp:
                resp.raise_for_status()
        save(a.root/"response.json",result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--route",choices=("auto","nccl"),default="auto")
    p.add_argument("--profiler",choices=("torch","cuda"),default="torch")
    p.set_defaults(cpu=None,stock="native",tp=2)
    a = p.parse_args()
    if len(set(os.getenv("CUDA_VISIBLE_DEVICES","").split(",")))!=2:
        p.error("expected two GPUs admitted by window.py")
    a.root = a.root.resolve()
    a.root.mkdir(parents=True,exist_ok=True)
    port = free_port()
    cmd = engine_args(a,port)
    cfg = {"profiler":a.profiler}
    if a.profiler=="torch":
        cfg.update(torch_profiler_dir=str(a.root/"profile"),torch_profiler_with_stack=False,
                   torch_profiler_activities=["CUDA"],torch_profiler_use_gzip=True,
                   ignore_frontend=True)
    cmd.extend(["--profiler-config",json.dumps(cfg,separators=(",",":"))])
    save(a.root/"probe.json",dict(**metadata(a.model),tp=2,route=a.route,profiler=a.profiler,
                                 command=cmd,prompt=128,output=4))
    with engine(a,cmd,port) as url:
        asyncio.run(measure(a,url))
    if a.profiler=="torch":
        stats = [parse_torch_trace(path) for path in sorted((a.root/"profile").rglob("*.json*"))
                 if "trace.json" in path.name]
        if len(stats)<2:
            raise ValueError("missing rank traces")
        save(a.root/"calls.json",stats)
        for row in stats:
            print(row["file"],row["counts"],row["sum_kernel_us"])


if __name__=="__main__":
    main()
