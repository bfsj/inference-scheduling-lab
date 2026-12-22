"""Real OpenAI completions over loopback. A cell is a complete 64-request replay."""
import argparse
import asyncio
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

from budget import CALIBRATION, DYNAMIC, WITH_COMM, fit
from collectives import summarize as nccl_timings
from replay import TRACE
from runtime import complete, free_port, metadata, save, vllm_args
import workloads
import capacity_rules as rules

HERE = Path(__file__).resolve().parent
BASE = ("native","fixed128","fixed1024","adaptive")
ARMS = (*BASE,*DYNAMIC)


def sequence(arms, rates, rounds, offset):
    """Rotate the starting position and reverse every second run."""
    if tuple(arms)==rules.MODES:
        yield from rules.rotate(arms, rates, rounds, offset)
        return
    for i in range(offset,offset+rounds):
        j = (i//2) % len(arms)
        order = arms[j:]+arms[:j]
        for rate in rates[::1 if i%2 == 0 else -1]:
            for mode in order[::1 if i%2 == 0 else -1]:
                yield dict(case=f"r{i+1}-{rate:g}-{mode}",round=i+1,rate=rate,mode=mode)


def engine_args(a, port):
    args = vllm_args(a.model,port,2048,1024,16,True)
    i = args.index("--max-num-batched-tokens")
    if a.stock and a.stock.startswith("fixed"):
        args[i+1] = a.stock[5:]
    else:
        del args[i:i+2]  # use the installed OPENAI_API_SERVER budget
    if a.stock == "adaptive":
        args.extend(["--long-prefill-token-threshold","128","--long-prefill-token-threshold-adaptive"])
    if not a.stock:
        name = "SyncBudgetScheduler" if a.cpu else "AsyncBudgetScheduler"
        args.extend(["--scheduler-cls","latency_scheduler."+name])
    args.extend(["--tensor-parallel-size", str(a.tp)])
    if a.cpu:
        args.extend(["--kv-cache-memory-bytes",str(2304*1024**2)])
    if a.route == "nccl":
        args.append("--disable-custom-all-reduce")
    return args


@contextmanager
def engine(a, command, port):
    env = dict(os.environ, SLO_CONTROL=str(a.root/"control.json"),
               PYTHONPATH=os.pathsep.join([str(HERE)] + ([str(a.cpu)] if a.cpu else [])))
    if a.tp > 1:
        env.update(NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,GRAPH,P2P,SHM,NET,ENV",
                   NCCL_DEBUG_FILE=str(a.root/"nccl-%p.log"))
    with (a.root/"server.log").open("x") as f:
        print(json.dumps(command),file=f,flush=True)
        # Stay inside window.py's process group. An external workload must
        # cause the whole test to stand down, including EngineCore/TP workers.
        proc = subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,env=env)
        try:
            stop = time.monotonic()+480
            url = f"http://127.0.0.1:{port}"
            while proc.poll() is None and time.monotonic() < stop:
                try:
                    with urlopen(url+"/health",timeout=2) as r:
                        if r.status == 200:
                            print("ready",time.time(),flush=True)
                            yield_url = url
                            break
                except OSError:
                    time.sleep(.25)
            else:
                raise RuntimeError("server unavailable, see server.log")
            yield yield_url
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=75)


def control(root, tag, mode, profile=None):
    tmp = root/"control.tmp"
    save(tmp,dict(case=tag,mode=mode,profile=profile))
    tmp.replace(root/"control.json")


def calibration_inputs(reps):
    for j in range(reps):
        for i,n in enumerate(CALIBRATION[::1 if j%2==0 else -1]):
            yield dict(id=f"p{j}-{n}",token_ids=[501+j*10+i]+[45]*(n-1),max_tokens=1)


async def replay(url, a, plan, trace, comm):
    import aiohttp
    # Don't recycle idle POST sockets across long trials. A stale socket
    # can fail on the next write. Never retry a scored request.
    opts = dict(timeout=aiohttp.ClientTimeout(total=plan["timeout_s"]),
                connector=aiohttp.TCPConnector(limit=128,force_close=True))
    profile = None
    async with aiohttp.ClientSession(**opts) as session:
        async def issue(req, when, tag, warm=False):
            name = tag+("-warm-" if warm else "-req-")+str(req["id"])
            extra = dict(request_id=name,cache_salt=tag)
            try:
                return await complete(session,url,req,when,extra)
            except Exception as exc:
                return dict(id=req["id"],error=type(exc).__name__,detail=str(exc)[:640],
                            end=time.time())

        async def warmup(tag, requests):
            data = [await issue(r,time.perf_counter(),tag,True) for r in requests]
            save(a.root/(tag+".warm.json"),data)
            if any("error" in r for r in data):
                raise RuntimeError("unsuccessful warmup: "+tag)
            return data

        control(a.root,"initial","native")
        await warmup("initial",trace["warmup"])
        if any(c["mode"] in DYNAMIC for c in plan["runs"]):
            control(a.root,"profile","native")
            await warmup("profile",calibration_inputs(plan["reps"]))
            steps = [json.loads(l) for l in (a.root/"steps.jsonl").read_bytes().splitlines()]
            profile = fit(steps,plan["reps"],comm)
            save(a.root/"profile.json",profile)
            print("calibrated",profile["envelope_ms"],flush=True)

        # The precommitted 10 rps bracket, if triggered, remains in the
        # very same service with the same measured calibration.
        initial_count=len(plan["runs"])
        for pos, trial in enumerate(plan["runs"], 1):
            tag = trial["case"]
            control(a.root,tag,trial["mode"],profile)
            await warmup(tag,trace["warmup"])
            begin = time.perf_counter()+.2
            rows = await asyncio.gather(*(issue(req,begin+i/trial["rate"],tag)
                                          for i,req in enumerate(trace["requests"])))
            # Atomic publication of a complete cell; interrupted cells remain unscored.
            tmp = a.root/(tag+".tmp")
            save(tmp,rows)
            tmp.replace(a.root/(tag+".json"))
            failed = sum("error" in r for r in rows)
            print(tag,"rows",len(rows),"errors",failed,"end",time.time(),flush=True)
            if failed:
                raise RuntimeError("incomplete cell: "+tag)
            await asyncio.sleep(.25)
            if pos==initial_count and rules.applicable(plan):
                decision=rules.bridge(a.root,plan["runs"][:initial_count])
                save(a.root/"bridge.json", decision)
                if decision["extend"]:
                    plan["runs"].extend(sequence(plan["arms"],[10],plan["rounds"],plan["offset"]))
                    save(a.root/"extended_plan.tmp",plan)
                    (a.root/"extended_plan.tmp").replace(a.root/"plan.json")
                print("bridge",decision["extend"],flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--cpu",type=Path,help="CPU wheel overlay for functional replay; no GPU timing")
    p.add_argument("--tp",type=int,choices=(1,2),default=1)
    p.add_argument("--route",choices=("auto","nccl"),default="auto")
    p.add_argument("--communication",type=Path,help="paired collectives directory")
    p.add_argument("--stock",choices=BASE,help="plain vllm serve with no scheduler plug-in")
    p.add_argument("--arms",nargs="+",choices=ARMS,default=[*BASE,"delay"])
    p.add_argument("--rates",type=float,nargs="+",default=[48,8,2])
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--reps",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--inputs",choices=workloads.PROFILES,default="original")
    a = p.parse_args()
    a.root = a.root.resolve()
    a.model = a.model.resolve()
    visible = os.getenv("CUDA_VISIBLE_DEVICES","")
    if a.cpu and (visible or a.tp != 1) or not a.cpu and (len(visible.split(",")) != a.tp or not visible):
        p.error("wrong number of visible devices")
    if a.tp == 1 and a.route != "auto":
        p.error("changing all-reduce requires TP=2")
    arms = [a.stock] if a.stock else a.arms
    if len(set(arms)) != len(arms) or min(a.rates)<=0 or len(a.rates)!=len(set(a.rates)) or a.rounds < 1:
        p.error("check replay cells")
    comm = None
    if set(arms).intersection(WITH_COMM):
        if a.tp != 2 or a.communication is None:
            p.error("comm requires measured TP=2 timings")
        meta = json.loads((a.communication/"collectives.json").read_bytes())
        if meta["visible"] != visible:
            p.error("must calibrate on the same physical GPUs, in the same order")
        comm = nccl_timings(a.communication)
    trace = json.loads(TRACE.read_bytes())
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if digest(a.model/"tokenizer.json") != trace["tokenizer_sha256"]:
        raise ValueError("wrong tokenizer")
    trace = workloads.prepare(a.inputs)
    if a.smoke:
        if a.inputs!="original":
            p.error("use the full 64-request trace for the long input control")
        trace["requests"] = trace["requests"][:6]
    port = free_port()
    cmd = engine_args(a,port)
    versions = metadata(a.model)
    if a.cpu:
        versions["cpu_overlay"] = [p.name for p in a.cpu.glob("vllm*.dist-info")]
    runs = list(sequence(arms,a.rates,a.rounds,a.offset))
    plan = dict(**versions, tp=a.tp,cpu=bool(a.cpu),stock=a.stock,route=a.route,
                group=os.getenv("PHYSICAL_GROUP"),smoke=a.smoke,trace=digest(TRACE),
                timeout_s=1800 if a.cpu and not a.smoke else 600,
                env={k:os.environ.get(k) for k in ("VLLM_CPU_OMP_THREADS_BIND","OMP_NUM_THREADS",
                    "MKL_NUM_THREADS","CUDA_DEVICE_ORDER","NCCL_P2P_DISABLE","NCCL_SHM_DISABLE",
                    "VLLM_WORKER_MULTIPROC_METHOD","PYTORCH_NVML_BASED_CUDA_CHECK")},
                inputs=a.inputs,effective_sha=workloads.digest(trace),
                client_force_close=True,affinity=sorted(os.sched_getaffinity(0)),
                model_config=digest(a.model/"config.json"),start=time.time(),arms=arms,
                rates=a.rates,rounds=a.rounds,offset=a.offset,reps=a.reps,command=cmd,runs=runs,
                source={n:digest(HERE/n) for n in ("budget.py","latency_scheduler.py",
                        "slo_bench.py","runtime.py","collectives.py","workloads.py","capacity_rules.py")},
                nccl_input=a.communication.name if a.communication else None)
    a.root.mkdir(parents=True,exist_ok=True)
    with (a.root/"plan.json").open("x") as f:
        json.dump(plan,f,indent=2)
    control(a.root,"initial","native")
    if comm:
        save(a.root/"communication.json",comm)
    with engine(a,cmd,port) as url:
        asyncio.run(replay(url,a,plan,trace,comm))
    save(a.root/"finished.json",dict(t=time.time(),cells=len(runs)))


if __name__ == "__main__":
    main()
