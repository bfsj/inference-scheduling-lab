"""Verify actual scheduler -> worker decisions on this branch (not the legacy skip arm)."""
import json
from collections import Counter,defaultdict
from pathlib import Path

def read(f):
    if f.exists():
        with f.open(encoding='utf8') as src:
            for line in src:
                if line.strip():yield json.loads(line)

def audit(sub):
    complete={f.stem for f in sub.glob('r[1-9]*-*.json')}
    groups=defaultdict(list)
    seen=set()
    for s in read(sub/'steps.jsonl'):
        if s['label'] not in complete:continue
        idx=s['skip_seq']
        assert idx not in seen
        seen.add(idx)
        groups[s['label']].append(s)
    workers={}
    for w in read(sub/'skip.jsonl'):
        if w['seq'] not in seen:continue
        assert w['seq'] not in workers
        workers[w['seq']]=w
    assert complete==groups.keys()
    result={}
    for label,batch in groups.items():
        arm=label.split('-')[1]
        count=Counter()
        for j,s in enumerate(batch):
            w=workers[s['skip_seq']]
            assert s['mode']==arm and s['b']==len(s['ids'])==w['batch']
            assert Counter(w['ids'])==Counter(s['ids']) and s['pre']==sum(s['pre_i'])
            assert s['pages']>=0 and s['pressure']==(s['pages']>s['usable'])
            bypass=arm in ('gate','both') and (s['pressure'] or s['debt'])
            assert s['bypass']==bypass==s['skip_requested']==w['skip']
            k=s['next_k']
            assert k==w['k']==w['draft_width'] and ((k==0)==bypass)
            assert s['skip_forced']==bool(bypass and s['skip_want'])
            # The server persists the "paused" marker across drained windows.
            # A fresh first step following another arm isn't an in-window recovery.
            if j:
                assert s['skip_resumed']==(batch[j-1]['skip_requested'] and not bypass)
            else:
                assert not s['debt']
            if bypass:
                assert s['skip_debt']>=s['b'] and w['worker_debt']>=s['b']
            else:
                assert s['skip_debt']==0
            assert s['cap']==(384 if arm in ('guard','split','block','both') and s['candidate'] and not bypass else 0)
            allocated_long=any(n>0 and long for n,long in zip(s['pre_i'],s['long_i']))
            assert s['limited']==bool(s['candidate'] and (arm=='guard' or
                (arm in ('both','split','konly') and not bypass and allocated_long)))
            if s['limited']:assert k==1
            if s['cap']:assert max(s['pre_i'])<=384
            count.update(dict(steps=1,matched=1,pre=s['pre'],skipped=int(w['skip']),
                    pressure=int(s['pressure']),forced=int(s['skip_forced']),
                    resume_k=int(j>0 and s['skip_resumed']),prior_window_resume=int(j==0 and s['skip_resumed']),
                    cap=int(bool(s['cap'])),empty_cap=int(bool(s['cap'] and not s['pre'])),
                    limited=int(s['limited']),empty_limit=int(s['limited'] and not s['pre']),
                    preempted=len(s['preempted']),resumed=len(s['resumed']),**{'k'+str(k):1}))
        assert count['steps']==sum(count['k'+str(k)] for k in (0,1,2,4))
        result[label]={k:count[k] for k in FIELDS}
        result[label].update(max_pages=max(s['pages'] for s in batch),usable=batch[0]['usable'],
            max_batch=max(s['b'] for s in batch),min_free=min(s['free'] for s in batch),
            first_skip=next((i for i,s in enumerate(batch,1) if s['skip_requested']),None))
    return result

FIELDS='steps matched pre skipped pressure forced resume_k prior_window_resume cap empty_cap limited empty_limit preempted resumed k0 k1 k2 k4 max_pages usable max_batch min_free first_skip'.split()
