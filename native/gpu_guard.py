"""Linux launcher. Log GPU occupancy, wait for idle, never signal unrelated jobs."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import time

import psutil
import pynvml as nv


def processes(handle):
    return {p.pid: p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, required=True, help="physical index")
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--idle", type=float, default=15)
    p.add_argument("--wait", type=float, default=90)
    p.add_argument("command", nargs="+")
    args = p.parse_args()
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(args.gpu)
    uuid = nv.nvmlDeviceGetUUID(h)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("x") as f:
        def sample(label, family=()):
            gpu = nv.nvmlDeviceGetUtilizationRates(h).gpu
            mem = nv.nvmlDeviceGetMemoryInfo(h)
            compute = processes(h)
            outside = sorted(set(compute) - set(family))
            info = dict(t=time.time(), utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        gpu=uuid, device=nv.nvmlDeviceGetName(h), phase=label, util=gpu,
                        used_bytes=mem.used, free_bytes=mem.free, processes=compute, external=outside)
            print(json.dumps(info), file=f, flush=True)
            return not outside and gpu == 0 and mem.used < 1024**3, outside
        start = time.monotonic()
        since = None
        while True:
            idle, _ = sample("baseline")
            now = time.monotonic()
            since = (since or now) if idle else None
            if since and now - since >= args.idle:
                break
            if now - start >= args.wait:
                raise SystemExit("No clean admission window. No benchmark launched.")
            time.sleep(.5)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONNOUSERSITE="1",
                   HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", LMCACHE_TRACK_USAGE="false",
                   DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false")
        proc = subprocess.Popen(args.command, env=env)
        owner = psutil.Process(proc.pid)
        seen = {proc.pid}
        contaminated = False
        while proc.poll() is None:
            try:
                seen.update(job.pid for job in owner.children(recursive=True))
            except psutil.NoSuchProcess:
                pass
            _, outside = sample("run", seen)
            if outside:
                # A child can start between the process tree snapshot and NVML query.
                try:
                    seen.update(job.pid for job in owner.children(recursive=True))
                except psutil.NoSuchProcess:
                    pass
                contaminated |= bool(set(outside) - seen)
            time.sleep(.25)
        sample("end", seen)
        if contaminated:
            raise SystemExit("Foreign or unclassified GPU process observed. Do not publish this run.")
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
