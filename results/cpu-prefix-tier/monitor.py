"""Gate a BF16 replay on 15 quiet seconds, then sample NVML every 50 ms."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import time

U, L, ptr = C.c_uint, C.c_ulonglong, C.byref
lib = C.CDLL("libnvidia-ml.so.1")
def structure(name, fields):
    return type(name, (C.Structure,), {"_fields_": fields})
Util = structure("Util", [("gpu", U), ("memory", U)])
Mem = structure("Mem", [(k,L) for k in ("total","free","used")])
Proc = structure("Proc", [("pid",U), ("used",L), ("gi",U), ("ci",U)])
Act = structure("Act", [("pid",U), ("stamp",L), ("sm",U), ("mem",U), ("enc",U), ("dec",U)])

def check(code, op):
    if code: raise RuntimeError((op,code))

def proc_meta(pid, root):
    def read(p):
        s = Path(f"/proc/{p}/stat").read_text()
        fields = s[s.rindex(")")+2:].split()
        return s[s.index("(")+1:s.rindex(")")], int(fields[1]), int(fields[19])
    try:
        name, parent, birth = read(pid)
        ancestor = pid
        while ancestor > 1 and ancestor != root:
            ancestor = read(ancestor)[1]
        role = "test" if pid == root else "worker" if ancestor == root else "other"
        return [name,parent,birth,role]
    except (OSError,ValueError):
        return [None,None,None,"unknown"]

def vector(fn, args, typ, tail=()):
    size = 64
    while True:
        buf, n = (typ*size)(), U(size)
        code = fn(*args, ptr(n),buf,*tail) if typ is Proc else fn(*args,buf,ptr(n),*tail)
        if code==7:  # NVML_ERROR_INSUFFICIENT_SIZE
            size=max(2*size,n.value); continue
        return code, list(buf[:n.value]) if not code else []


def main():
    import signal
    import gzip
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("uuid")
    ap.add_argument("directory", type=Path)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.command
    if cmd[:1] == ["--"]:
        cmd = cmd[1:]
    if not cmd:
        ap.error("missing benchmark command")
    args.directory.mkdir(exist_ok=False)
    check(lib.nvmlInit_v2(), "init")
    handle = C.c_void_p()
    check(lib.nvmlDeviceGetHandleByUUID(args.uuid.encode(), ptr(handle)), "UUID")
    device = subprocess.check_output(["nvidia-smi", "-i", args.uuid,
        "--query-gpu=index,uuid,pci.bus_id,name,driver_version,memory.total,power.limit,compute_mode",
        "--format=csv"], text=True)
    (args.directory / "device.txt").write_text(device)
    child = quiet = ended = None
    start = deadline = time.monotonic()
    last = 0
    problem = None
    meta = dict(command=cmd, device=args.uuid, start_ns=time.time_ns(), period_s=0.05,
                required_quiet_s=15, baseline_timeout_s=50, monitor_pid=os.getpid())
    try:
        with gzip.open(args.directory / "nvml.jsonl.gz", "xt") as stream, (args.directory / "job.log").open("x") as log:
            while True:
                now = time.monotonic()
                wall = time.time_ns()
                u, mem = Util(), Mem()
                check(lib.nvmlDeviceGetUtilizationRates(handle,ptr(u)), "util")
                check(lib.nvmlDeviceGetMemoryInfo(handle,ptr(mem)), "memory")
                root = child.pid if child else None
                procs, actrows = [], []
                for typ, name in (("C","nvmlDeviceGetComputeRunningProcesses_v2"),("G","nvmlDeviceGetGraphicsRunningProcesses_v2")):
                    code, rows = vector(getattr(lib,name),[handle],Proc)
                    check(code,name)
                    for p in rows:
                        procs.append([p.pid,typ,p.used,*proc_meta(p.pid,root)])
                code, rows = vector(lib.nvmlDeviceGetProcessUtilization,[handle],Act,[L(last)])
                if code not in (0,6):
                    check(code,"process utilization")
                if rows:
                    last = max(p.stamp for p in rows)
                for p in rows:
                    actrows.append([p.stamp,p.pid,p.sm,p.mem,p.enc,p.dec,*proc_meta(p.pid,root)])
                stage = "baseline" if not child else "run" if ended is None else "tail"
                row = dict(wall_ns=wall, mono_ns=time.monotonic_ns(), stage=stage, gpu=u.gpu,
                           mem_bytes=mem.used, root=root, procs=procs, activity=actrows)
                print(json.dumps(row,separators=(",",":")),file=stream)
                foreign = any(p[1]=="C" and p[-1] not in ("test","worker") for p in procs)
                since = meta.get("child_start_ns",meta["start_ns"])
                other_active = any(p[0]*1000>=since and p[1]!=root and p[-1] not in ("test","worker")
                                   and any(0 < v <= 100 for v in p[2:6]) for p in actrows)
                if not child:
                    if foreign or other_active or u.gpu:
                        quiet = None
                    elif quiet is None:
                        quiet = now
                    if quiet is not None and now - quiet >= 15:
                        env = dict(os.environ,CUDA_VISIBLE_DEVICES=args.uuid)
                        meta["child_start_ns"] = time.time_ns()
                        child = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,
                                                 start_new_session=True)
                        meta["child_pid"] = child.pid
                    elif now - start >= 50:
                        problem = "no 15-second clean interval"
                        break
                elif child.poll() is None:
                    if foreign or other_active:
                        problem = "external or unattributed GPU activity"
                        break
                elif ended is None:
                    ended = now
                    meta["child_stop_observed_ns"] = wall
                elif now-ended >= 3:
                    break
                deadline = max(deadline + 0.05,time.monotonic())
                time.sleep(max(0,deadline-time.monotonic()))
    finally:
        if child and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            child.wait(timeout=30)
        meta.update(end_ns=time.time_ns(), blocker=problem, exit_code=None if not child else child.returncode)
        (args.directory / "monitor.json").write_text(json.dumps(meta,indent=2))
    return 73 if problem else child.returncode


if __name__ == "__main__":
    sys.exit(main())

