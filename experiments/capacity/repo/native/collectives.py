"""Timing for two *physical* GPUs, not two independent model replicas.

The reported time is the slower of the two rank means for each paired block.
The CUDA event interval includes host launch starvation and inter-rank waits.
No round is filtered. Message sizes are logical shapes, not wire bytes.
"""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from random import Random
import statistics as stats
import subprocess
import sys
import time

from runtime import free_port, save

TOKENS = (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
OPS = ("all_reduce", "all_gather", "reduce_scatter")


def cases(rounds):
    for i in range(rounds):
        block = [(op, n) for op in OPS for n in TOKENS]
        Random(419+i).shuffle(block)
        for op, n in block:
            yield i, op, n


def worker(rank, port, root, rounds, repeats):
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if torch.cuda.device_count() != 2 or not torch.cuda.is_bf16_supported():
        raise ValueError("Expected exactly two BF16-capable GPUs")
    save(root/f"device-{rank}.json", dict(rank=rank, cuda=torch.version.cuda,
        torch=torch.__version__, nccl=torch.cuda.nccl.version(),
        device=str(torch.cuda.get_device_properties(rank)), uuid=os.environ["CUDA_VISIBLE_DEVICES"],
        peer=torch.cuda.can_device_access_peer(rank, 1-rank), pid=os.getpid()))
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=2,
                            rank=rank, device_id=device, timeout=timedelta(seconds=90))
    try:
        with (root/f"rank-{rank}.jsonl").open("x") as f:
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            for i, op, n in cases(rounds):
                count = n * 2560
                x = torch.full((count,), rank+1, dtype=torch.bfloat16, device=device)
                if op == "all_reduce":
                    def call():
                        dist.all_reduce(x)
                    call()
                    ok = bool((x == 3).all())
                    x.zero_()  # repeated in-place sums must stay finite
                elif op == "all_gather":
                    y = torch.empty_like(x)
                    part = x[:count//2]
                    def call():
                        dist.all_gather_into_tensor(y, part)
                    call()
                    ok = bool((y[:count//2] == 1).all() & (y[count//2:] == 2).all())
                else:
                    x[count//2:] += 2
                    y = torch.empty_like(x[:count//2])
                    def call():
                        dist.reduce_scatter_tensor(y, x)
                    call()
                    ok = bool((y == 3+4*rank).all())
                if not ok:
                    raise AssertionError((rank, op, n))
                for _ in range(8):
                    call()
                dist.barrier(device_ids=[rank])
                torch.cuda.synchronize()
                t = time.time()
                tic = time.perf_counter()
                start.record()
                for _ in range(repeats):
                    call()
                stop.record()
                stop.synchronize()
                wall = (time.perf_counter()-tic)*1e6/repeats
                event = start.elapsed_time(stop)*1000/repeats
                print(json.dumps(dict(t=t, end=time.time(), rank=rank, round=i, op=op, tokens=n,
                    logical_bytes=count*2, repeats=repeats, verified=ok, wall_us=wall,
                    event_us=event)), file=f, flush=True)
    finally:
        dist.destroy_process_group()


def summarize(root):
    cfg = json.loads((root/"collectives.json").read_bytes())
    devices = [json.loads((root/f"device-{i}.json").read_bytes()) for i in range(2)]
    if any(d["rank"] != i or d["uuid"] != cfg["visible"] for i,d in enumerate(devices)):
        raise ValueError("device/plan mismatch")
    if len(set(cfg["visible"].split(","))) != 2:
        raise ValueError("expected two distinct devices")
    by = {}
    for rank in range(2):
        records = [json.loads(l) for l in (root/f"rank-{rank}.jsonl").read_bytes().splitlines()]
        if [(r["round"],r["op"],r["tokens"]) for r in records] != list(cases(cfg["rounds"])):
            raise ValueError("incomplete, duplicate or shuffled measurements")
        for r in records:
            if not (r["rank"] == rank and r["verified"] and r["repeats"] == cfg["repeats"]
                    and r["logical_bytes"] == r["tokens"]*5120 and r["wall_us"] > 0
                    and r["event_us"] > 0 and r["end"] >= r["t"]):
                raise ValueError(r)
            key = r["op"], r["tokens"], r["round"]
            by.setdefault(key, []).append(r)
    result = {}
    for op in OPS:
        for n in TOKENS:
            rows = [by[op,n,i] for i in range(cfg["rounds"])]
            per = {}
            for name in ("event_us", "wall_us"):
                vals = [max(r[name] for r in ranks) for ranks in rows]
                per[name] = dict(rounds=vals, median=stats.median(vals), lo=min(vals), hi=max(vals))
            result.setdefault(op, {})[str(n)] = per
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--rank", type=int)
    p.add_argument("--port", type=int)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.rank is not None:
        return worker(args.rank,args.port,args.root,args.rounds,args.repeats)
    root = args.root.resolve()
    if not args.report:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if len(set(visible.split(","))) != 2 or len(visible.split(",")) != 2:
            p.error("run via window.py with two GPUs")
        root.mkdir(parents=True, exist_ok=True)
        with (root/"collectives.json").open("x") as f:
            json.dump(dict(visible=visible, group=os.environ.get("PHYSICAL_GROUP"),
                start=time.time(), warmup=8, rounds=args.rounds, repeats=args.repeats,
                dtype="bfloat16", width=2560, tokens=TOKENS, seed=419), f, indent=2)
        port = free_port()
        children = []
        try:
            for rank in range(2):
                env = dict(os.environ, NCCL_DEBUG="INFO", NCCL_DEBUG_FILE=str(root/f"nccl-{rank}.log"),
                           NCCL_DEBUG_SUBSYS="INIT,GRAPH,P2P,SHM,NET,COLL,ENV")
                cmd = [sys.executable,__file__,str(root),"--rank",str(rank),"--port",str(port),
                       "--rounds",str(args.rounds),"--repeats",str(args.repeats)]
                children.append(subprocess.Popen(cmd,env=env))
            while any(c.poll() is None for c in children):
                if any(c.returncode for c in children):
                    raise RuntimeError("rank exited before completion")
                time.sleep(.1)
            if any(c.returncode for c in children):
                raise RuntimeError("rank failed")
        finally:
            for c in children:
                if c.poll() is None:
                    c.terminate()
                    c.wait(timeout=10)
    summary = summarize(root)
    if not args.report:
        save(root/"timings.json",summary)
    print("tokens,logical_KiB," + ",".join(op+"_us" for op in OPS))
    for n in TOKENS:
        print(n, n*5, *(round(summary[op][str(n)]["event_us"]["median"],3)
                        for op in OPS), sep=",")


if __name__ == "__main__":
    main()
