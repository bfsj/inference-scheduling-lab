"""Read-only host observer. python -Bu long_host.py test01; touch test01.stop.
No commands or process names. Sample interval 0.5s. PID accounting ~2s.
"""
import json, os, sys, time
from collections import defaultdict
from pathlib import Path
import psutil
import pynvml as nv

def cores(text):
    cpus = set()
    for s in text.strip().split(','):
        x = s.split('-')
        cpus.update(range(int(x[0]), int(x[-1])+1))
    return sorted(cpus)

def stat(pid):
    # /proc/pid/stat; skip arbitrary process names. No command lines are read.
    with open('/proc/%s/stat'%pid,'rb') as f:
        r=f.read().rsplit(b') ',1)[1].split()
    return (int(r[1]), int(r[2]), int(r[3]), int(r[19]), int(r[11])+int(r[12]), int(r[36]))

def cpu_pool(last, dt, ticks):
    cur={}; rows=[]; groups=defaultdict(lambda:[0.,0,0])
    errors=0
    for k in os.listdir('/proc'):
        if not k.isdecimal():continue
        try:p,g,s,start,cpu,core=stat(k)
        except (OSError,IndexError,ValueError):
            errors+=1;continue
        pid=int(k); cur[pid]=(start,cpu)
        if pid not in last or last[pid][0]!=start or dt<=0:continue
        delta=(cpu-last[pid][1])/(dt*ticks)
        if delta<=0:continue
        rows.append([pid,p,g,s,start,core,round(delta,3)])
        a=groups[(p,g,s)]
        a[0]+=delta;a[1]+=1
        if a[2]==0:a[2]=pid
    rows.sort(key=lambda r:-r[-1])
    pools=[[*key,round(v[0],3),v[1],v[2]] for key,v in groups.items()]
    pools.sort(key=lambda r:-r[3])
    return cur,dict(pid_dt=round(dt,4),top=rows[:8],pools=pools[:8],miss=errors,seen=len(cur))

def card(h):
    d={}
    for key,fn in [('compute',nv.nvmlDeviceGetComputeRunningProcesses),('graphics',nv.nvmlDeviceGetGraphicsRunningProcesses)]:
        try:d[key]={p.pid:p.usedGpuMemory for p in fn(h)}
        except nv.NVMLError as e:d[key]=None; d[key+'_error']=str(e)
    try:d.update(util=nv.nvmlDeviceGetUtilizationRates(h).gpu,used=nv.nvmlDeviceGetMemoryInfo(h).used)
    except nv.NVMLError as e:d.update(util=None,used=None,error=str(e))
    return d

def main(prefix):
    out=Path(prefix+'.host.jsonl');stop=Path(prefix+'.stop')
    if stop.exists():raise SystemExit('Use a fresh prefix (stop already exists)')
    try:os.nice(10)
    except OSError:pass
    node='/sys/devices/system/node/node0/cpulist'
    try:ids=cores(Path(node).read_text())
    except (OSError,ValueError):ids=[]
    ticks=os.sysconf('SC_CLK_TCK')
    nv.nvmlInit()
    try:
        handles=[nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
        uuids=[nv.nvmlDeviceGetUUID(h) for h in handles]
        uuids=[u.decode() if isinstance(u,bytes) else u for u in uuids]
        with out.open('x',buffering=1) as f:
            def put(**d):print(json.dumps(d,separators=(',',':')),file=f)
            start=time.monotonic()
            put(phase='config',t=time.time(),mono=start,uuids=uuids,numa0=ids,cpu_count=psutil.cpu_count(),
                pid=os.getpid(),ticks=ticks,interval=.5,limit=9800,top_fields='pid ppid pgid sid start_ticks last_core cpu_cores',
                pool_fields='ppid pgid sid cpu_cores active_processes sample_pid')
            psutil.cpu_percent();psutil.cpu_percent(percpu=True)
            last_t=start;last,_=cpu_pool({},0,ticks)
            deadline=start+.5;end=start+9800
            while not stop.exists():
                now=time.monotonic()
                if now>=end:break
                if now<deadline:
                    time.sleep(min(deadline-now,end-now));continue
                row=dict(phase='observe',t=time.time(),mono=now,cpu=psutil.cpu_percent(),load1=os.getloadavg()[0])
                allc=psutil.cpu_percent(percpu=True)
                subset=[allc[i] for i in ids if i<len(allc)]
                row['numa0']=round(sum(subset)/len(subset),2) if subset else None
                row['cores0']=subset
                row['cards']=[card(h) for h in handles]
                if now-last_t>=1.95:
                    last,row['proc']=cpu_pool(last,now-last_t,ticks);last_t=now
                row['observer_ms']=round((time.monotonic()-now)*1000,2)
                put(**row)
                deadline+=.5
                if deadline<time.monotonic():deadline=time.monotonic()+.5
            put(phase='exit',t=time.time(),mono=time.monotonic(),reason='stop' if stop.exists() else 'limit',cpu_s=time.process_time())
    finally:nv.nvmlShutdown()

if __name__=='__main__':main(sys.argv[1])
