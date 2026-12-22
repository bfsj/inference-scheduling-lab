"""Independent offline recheck of the Docker GPU attribution, using only the saved samples."""
import sys
from pathlib import Path
from collections import Counter
from statistics import median
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/"repo/native"))
from slo_report import data,lines,require,audit_window
def bounds(root):
    """Scored interval per cell, using actual request walls."""
    def interval(rows): return min(r['start'] for r in rows),max(r['end'] for r in rows)
    if (root/'probe.json').exists(): return {'profile':interval([data(root,'response.json')])}
    if (root/'collectives.json').exists():
        raw=lines(root,'rank-0.jsonl')+lines(root,'rank-1.jsonl')
        return {'comm':(min(r['t'] for r in raw),max(r['end'] for r in raw))}
    if (root/'replay').exists():
        return {f'{j}-{v}':interval(data(root/'replay',f'{j}-{v}.json')) for j in range(6) for v in (2,8,48)}
    return {c['case']:interval(data(root,c['case']+'.json')) for c in data(root,'plan.json')['runs']}

def ownership(root):
    periods=bounds(root)
    start=min(t[0] for t in periods.values())
    end=max(t[1] for t in periods.values())
    window=audit_window(root,start=start,end=end)
    stream=lines(root,'monitor.jsonl')
    ranks={}
    if (root/'collectives.json').exists():
        ranks={str(i):data(root,'device-'+str(i)+'.json')['pid'] for i in range(2)}
    summary=Counter()
    previous=set()
    confirmed={}
    bound={}
    scored={tag:0 for tag in periods}
    gpu={str(i):[] for i in window['group']}
    owners={str(i):set() for i in window['group']}
    maxmiss=0
    # A four-token profiler probe may lie between two 250ms polls. Explicitly
    # distinguish bracket-only coverage from direct samples. Never apply this
    # exception to serving or NCCL timing runs.
    side=set()
    if 'profile' in periods:
        run_times=[r['t'] for r in stream if r['phase']=='run']
        if not any(start<=t<=end for t in run_times):
            left=max(t for t in run_times if t<start)
            right=min(t for t in run_times if t>end)
            require(right-left<=.5,'profiling request has insufficient nearby evidence')
            side={left,right}
    for r in stream:
        if r['phase'] not in {'run','exit'}:continue
        summary['samples']+=1
        mapping=r.get('host_to_local',{})
        local=r['local_gpu_children']
        visible=set()
        draining={str(h) for h in r['draining_host_pids']}
        require(draining<=previous,'new host in draining set')
        require(set(int(k) for k in local)<=set(r['child_pids']),'worker outside process tree')
        require(len(set(mapping.values()))==len(mapping),'PID collision')
        tag=next((t for t,(a,b) in periods.items() if a<=r['t']<=b),None)
        if tag:scored[tag]+=1
        elif r['t'] in side:tag='profile-only-neighbor'
        for i,c in r['cards'].items():
            raw=c['nvml_pid_bytes']
            visible.update(raw)
            require(not c['outside'],'unattributed NVML process')
            require({str(mapping.get(h,h)):amt for h,amt in raw.items()}==c['pid_bytes'],'modified memory sample')
            missing=set(raw)-set(mapping)
            require(missing==set(map(str,c['group_only'])),'missing uncertainty marker')
            if missing:summary['group_only_gpu_samples']+=1
            if tag:
                require(len(raw)==1 and not missing and not draining,
                        f'{tag}: no unambiguous worker on card {i} at {r["t"]}')
                pid=next(iter(mapping[h] for h in raw))
                require(pid==ranks.get(i,pid),'NCCL rank does not match inferred worker')
                owners[i].add(pid)
                gpu[i].append(c)
            for h in raw:
                if h not in mapping: continue
                k=mapping[h]
                rec=local[str(k)]
                require(rec['uvm']>0 and rec['counts'][i]>=1 and k in r['host_candidates'][h],
                        'missing device file evidence')
                identity=(k,rec['start'])
                require(bound.setdefault(h,identity)==identity,'host PID remapped')
                if h in draining:
                    maxmiss=max(maxmiss,r['mono']-confirmed[h])
                    require(rec.get('draining') and maxmiss<=1.0,'unbounded exit allowance')
                else:
                    confirmed[h]=r['mono']
                    if tag:
                        require(rec['counts'][i]>=8,'missing compute context files')
                        if len(gpu)>1:
                            require(all(v*1.5<rec['counts'][i] for j,v in rec['counts'].items() if i!=j),'unclear device owner')
        if draining:summary['exit_lag']+=1
        require(set(mapping)<=visible,'PID assigned but not sampled')
        require(len(visible)<=len(local),'too many host GPU processes')
        previous=visible
    require(all(v>0 for v in scored.values()) or (set(scored)=={'profile'} and len(side)==2),
            'missing during-cell observations')
    expected=6 if (root/'replay').exists() else 1
    require(all(len(x)==expected for x in owners.values()),'worker changed during scored interval')
    require(len(set.union(*owners.values()))==expected*len(gpu),'unexpected worker sharing')
    return dict(run=root.name,cells=len(periods),baseline_s=window['baseline_s'],
        run_samples=window['run_samples'],max_spacing_s=window['max_sample_period_s'],
        scored_samples=sum(scored.values()),min_per_cell=min(scored.values()),
        bracket_only_s=max(side)-min(side) if side else None,
        group_only_gpu_samples=summary['group_only_gpu_samples'],draining_polls=summary['exit_lag'],
        max_draining_s=maxmiss,scored_worker_pids='/'.join(','.join(map(str,sorted(o))) for o in owners.values()),
        peak_temp_C='/'.join(str(max(c.get('temp_c') or 0 for c in samples)) for samples in gpu.values()),
        median_sm_mhz='/'.join(str(median(c.get('sm_mhz') or 0 for c in samples)) for samples in gpu.values()))
if __name__=="__main__":
    for p in sys.argv[1:]: print(ownership(Path(p)))
