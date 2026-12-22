"""Run native/window.py with Docker local / host GPU process evidence.

NVML reports host IDs absent in this container. Leave all raw rows intact in
nvml_pid_bytes and preserve unassigned host IDs in pid_bytes when a specific
matching cannot be inferred. Admission, exit policy, and rates are upstream.
One NVML PID requires one distinct child with UVM and a live FD to every
device where it appears. A new outside PID with no candidate stops the run.
Assignments based on device ownership are evidence, not a host PID namespace.
"""
import sys, os, collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent / 'repo/native'))
import window as w

raw_sample = w.sample
minors = {}
links = {}
last_live = {}
previous_poll = set()
def local_evidence(family):
    active = {}
    for pid in family:
        root = Path('/proc') / str(pid)
        try:
            fds = os.listdir(root/'fd')
            refs=collections.Counter()
            for fd in fds:
                try: name=os.readlink(root/'fd'/fd)
                except OSError: continue
                if name.startswith('/dev/nvidia'): refs[name]+=1
            counts={i:refs[n] for i,n in minors.items() if refs[n]}
            if counts and refs['/dev/nvidia-uvm']:
                active[pid]=dict(counts=counts, uvm=refs['/dev/nvidia-uvm'],
                                 comm=(root/'comm').read_text().strip(),
                                 start=(root/'stat').read_text().rsplit(')',1)[1].split()[19])
        except (OSError,IndexError):
            continue
    return active

def assign(cards,local,previous):
    # Require an injective match. Resolve per-PID attribution only where
    # unambiguous or supported by unique dominant device evidence on both sides.
    use={}
    for i, c in cards.items():
        for pid,b in c['pid_bytes'].items(): use.setdefault(pid,{})[i]=b or 0
    candidates={}
    for pid, amounts in use.items():
        possible=[k for k,rec in local.items() if set(amounts)<=set(rec['counts'])]
        if pid in previous:
            k,birth=previous[pid]
            possible=[k] if k in possible and local[k]['start']==birth else []
        candidates[pid]=possible
    def search(items, used):
        if not items: return True
        head,*rest=items
        return any(search(rest,used|{k}) for k in candidates[head] if k not in used)
    hosts=sorted(candidates,key=lambda p:len(candidates[p]))
    if len(hosts)>len(local) or not search(hosts,set()): return {}, sorted(hosts),candidates
    mapping={}
    for pid, choices in candidates.items():
        if len(choices)==1:
            mapping[pid]=choices[0]
        else:
            # Local GPU FDs and per-host allocated memory must independently
            # select the same unique device with a clear separation.
            def dominant(vals,minimum,ratio):
                r=sorted(((v,i) for i,v in vals.items()),reverse=True)
                if r and r[0][0]>=minimum and (len(r)==1 or r[0][0]>ratio*r[1][0]):
                    return r[0][1]
            home=dominant(use[pid],150*1024**2,2)
            if home is not None and sum(dominant(v,150*1024**2,2)==home for v in use.values())==1:
                best=[k for k in choices if dominant(local[k]['counts'],8,1.5)==home]
                if len(best)==1: mapping[pid]=best[0]
    if len(set(mapping.values()))!=len(mapping):
        mapping={p:k for p,k in mapping.items() if list(mapping.values()).count(k)==1}
    return mapping,[],candidates

def observed(handles, indices, family=()):
    if not minors:
        minors.update({i:f'/dev/nvidia{w.nv.nvmlDeviceGetMinorNumber(h)}' for i,h in handles.items()})
    before=local_evidence(family) if family else {}
    row=raw_sample(handles, indices, family)
    if not family: return row
    after=local_evidence(family)
    local=before|after
    # File descriptors close slightly before the driver drops the SAME
    # previously bound host PID. Never whitelist a new PID during shutdown.
    now={pid for card in row['cards'].values() for pid in card['pid_bytes']}
    ended=[]
    for h in now & previous_poll & set(last_live):
        when,k,rec=last_live[h]
        if k not in local and row['mono']-when <= 1.0 and k in family:
            local[k]=dict(rec,draining=True)
            ended.append(h)
    row['draining_host_pids']=ended
    m,bad,candidates=assign(row['cards'],local,links)
    if bad:
        # Also account for a child created between refresh() and NVML poll.
        try: family.update(c.pid for c in w.psutil.Process(child_root()).children(recursive=True))
        except (w.psutil.NoSuchProcess, StopIteration): pass
        local.update(local_evidence(family))
        m,bad,candidates=assign(row['cards'],local,links)
    if not bad:
        for host,pid in m.items():
            links.setdefault(host,(pid,local[pid]['start']))
            if not local[pid].get('draining'): last_live[host]=(row['mono'],pid,local[pid])
    previous_poll.clear()
    previous_poll.update(now)
    row.update(minor_nodes=minors,local_gpu_children=local,host_candidates=candidates,
               host_to_local=m,pid_origin='NVML host, local child inferred from device FDs',
               child_pids=sorted(family))
    for card in row['cards'].values():
        raw=card['nvml_pid_bytes']=card['pid_bytes']
        card['pid_bytes']={m.get(h,h):b for h,b in raw.items()}
        card['outside']=[h for h in raw if h in bad]
        card['group_only']=[h for h in raw if h not in m]
    return row

def child_root():
    return next(c.pid for c in w.psutil.Process().children() if os.getpgid(c.pid)==c.pid)

if __name__=='__main__':
    w.sample=observed
    w.main()
