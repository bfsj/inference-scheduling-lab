"""Run ONE Linux benchmark in a clean single- or multi-GPU window.

Wait in NVML, without creating CUDA contexts. Candidate groups are physical
indices in preference order. The same lock directory must be used by competing
launchers from this project. This is not an exclusive cluster reservation.
"""
import argparse
from collections import deque
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import psutil
import pynvml as nv


def sample(handles, indices, family=()):
    cards = {}
    for i in indices:
        h = handles[i]
        procs = {x.pid: x.usedGpuMemory for x in nv.nvmlDeviceGetComputeRunningProcesses(h)}
        mem = nv.nvmlDeviceGetMemoryInfo(h)
        load = nv.nvmlDeviceGetUtilizationRates(h)
        cards[i] = dict(used=mem.used, free=mem.free, gpu=load.gpu, mem=load.memory,
                        pid_bytes=procs, outside=sorted(procs.keys()-set(family)))
        if family:
            # Optional hardware context. Utilization and process ownership
            # above remain required even on boards without clock telemetry.
            for key,reader,args in (
                    ("sm_mhz",nv.nvmlDeviceGetClockInfo,(nv.NVML_CLOCK_SM,)),
                    ("memory_mhz",nv.nvmlDeviceGetClockInfo,(nv.NVML_CLOCK_MEM,)),
                    ("power_mw",nv.nvmlDeviceGetPowerUsage,()),
                    ("temp_c",nv.nvmlDeviceGetTemperature,(nv.NVML_TEMPERATURE_GPU,))):
                try:
                    cards[i][key] = reader(h,*args)
                except nv.NVMLError:
                    cards[i][key] = None
    return dict(t=time.time(), mono=time.monotonic(), cards=cards, load1=os.getloadavg()[0])


def lock(group, directory, stack):
    with ExitStack() as locks:
        for i in sorted(group):
            f = locks.enter_context((directory/f".scheduler-gpu-{i}").open("a"))
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
        stack.enter_context(locks.pop_all())
    return True


def admit(args, handles, write, stack):
    if args.lock_only:
        if args.stop and args.stop.exists():
            raise SystemExit(75)
        g, = args.groups
        if not lock(g, args.locks, stack):
            write("lock_busy", group=g, t=time.time())
            raise SystemExit(75)
        write("lock_only", group=g, t=time.time())
        return g
    begin = time.monotonic()
    since, last, report = {}, begin, begin-30
    recent = deque(maxlen=int(2*max(args.idle, args.idle_zero))+10)
    while True:
        s = sample(handles, handles)
        now = s["mono"]
        if now-last > 2:
            since.clear()
        last = now
        recent.append(s)
        for i, c in s["cards"].items():
            if c["gpu"] == 0 and not c["pid_bytes"] and c["used"] < 1024**3:
                since.setdefault(i, now)
            else:
                since.pop(i, None)
        if now-report >= 30:
            write("waiting", **s)
            report = now
        for g in args.groups:
            if all(i in since and now-since[i] >= (max(args.idle, args.idle_zero)
                                                    if i == 0 else args.idle) for i in g):
                if lock(g, args.locks, stack):
                    for item in recent:
                        if item["mono"] >= max(since[i] for i in g):
                            write("baseline", **item)
                    return g
        if now-begin >= args.wait or (args.stop and args.stop.exists()):
            write("no_window", **s)
            raise SystemExit(75)
        time.sleep(.5)


def finish(proc):
    # Only the process group created by this launcher. Never act on NVML PIDs.
    if proc.poll() is None:
        # The launcher itself can exit before its vLLM worker. Keep handles
        # with creation times so recycled PIDs can never be signalled here.
        try:
            family = psutil.Process(proc.pid).children(recursive=True)
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError,psutil.NoSuchProcess):
            return
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        _, alive = psutil.wait_procs(family, timeout=8)
        for child in alive:
            try:
                if child.is_running() and os.getpgid(child.pid) == proc.pid:
                    child.kill()
            except (ProcessLookupError,psutil.NoSuchProcess):
                pass
        psutil.wait_procs(alive,timeout=5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", required=True, help="e.g. 1,2 0,1 0,2")
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--lock-only", action="store_true")
    p.add_argument("--idle", type=float, default=15)
    p.add_argument("--idle-zero", type=float, default=15, help="optional courtesy delay for GPU 0")
    p.add_argument("--wait", type=int, default=3600)
    p.add_argument("--limit", type=int, default=1200, help="maximum runtime in seconds")
    p.add_argument("--locks", type=Path, default=Path.cwd())
    p.add_argument("--stop", type=Path, help="exit during admission if this file exists")
    p.add_argument("command", nargs="+", help="after --, with {out} for the run directory")
    args = p.parse_args()
    args.groups = [tuple(map(int, s.split(","))) for s in args.groups]
    if any(len(set(g)) != len(g) for g in args.groups) or (not args.lock_only and args.idle < 15):
        p.error("duplicate GPU or idle < 15s")
    args.out.mkdir(parents=True)
    nv.nvmlInit()
    handles = {i: nv.nvmlDeviceGetHandleByIndex(i) for g in args.groups for i in g}
    ids = {i: nv.nvmlDeviceGetUUID(h) for i,h in handles.items()}
    with ExitStack() as stack, (args.out/"monitor.jsonl").open("x") as log:
        def write(phase, **data):
            print(json.dumps(dict(phase=phase, **data)), file=log, flush=True)
        write("config", t=time.time(), uuids=ids, args=vars(args) | {
            "out": str(args.out), "locks": str(args.locks), "stop": str(args.stop)},
            devices={i:nv.nvmlDeviceGetName(h) for i,h in handles.items()},
            driver=nv.nvmlSystemGetDriverVersion())
        g = admit(args, handles, write, stack)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(ids[i] for i in g),
                   PHYSICAL_GROUP=",".join(map(str,g)), PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1",
                   VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false")
        command = [s.replace("{out}", str(args.out.resolve())) for s in args.command]
        start = time.monotonic()
        with (args.out/"run.log").open("x") as out:
            proc = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            root = psutil.Process(proc.pid)
            seen = {proc.pid}
            write("launch", t=time.time(), group=g, command=command, pid=proc.pid)
            reason = ""
            def refresh():
                try:
                    seen.update(child.pid for child in root.children(recursive=True))
                except psutil.NoSuchProcess:
                    pass
            def interrupted(*_):
                raise KeyboardInterrupt
            signal.signal(signal.SIGTERM, interrupted)
            try:
                while proc.poll() is None:
                    refresh()
                    s = sample(handles, g, seen)
                    if any(c["outside"] for c in s["cards"].values()):
                        refresh()
                        for c in s["cards"].values():
                            c["outside"] = sorted(set(c["outside"])-seen)
                    write("run", **s)
                    if any(c["outside"] for c in s["cards"].values()):
                        reason = "external_or_unknown"
                        break
                    if time.monotonic()-start > args.limit:
                        reason = "timeout"
                        break
                    time.sleep(.25)
            except KeyboardInterrupt:
                reason = "interrupted"
            finally:
                finish(proc)
                write("exit", **sample(handles, g, seen), reason=reason, rc=proc.poll())
            raise SystemExit(76 if reason else proc.returncode)


if __name__ == "__main__":
    main()
