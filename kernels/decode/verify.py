"""Audit one device's measurements with the Python standard library."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(root, tag):
    return [json.loads(line) for line in (root/(tag+'.jsonl')).read_bytes().splitlines()]


def audit_device(root, tag):
    data = read(root, tag+'-gpu')
    assert data[-1]['phase'] == 'exit' and data[-1]['rc'] == 0
    pre = [x for x in data if x['phase']=='baseline']
    work = [x for x in data if x['phase']=='run']
    assert pre[-1]['t'] - pre[0]['t'] >= 15
    assert all(x['procs']==x['gpu']==0 and x['used']<1024**3 for x in pre)
    assert all(x['outside']==0 for x in work)
    assert all(x['t']<y['t'] for x,y in zip(data,data[1:]))
    interval = max(y['t']-x['t'] for x,y in zip(work,work[1:]))
    assert interval < 2
    records = read(root,tag)
    for row in records:
        lo = row.get('begin',row.get('start',row.get('at')))
        hi = row.get('stop',row.get('at'))
        assert work[0]['t'] <= lo <= hi <= work[-1]['t']
    print(f'{tag} monitor: {len(pre)} baseline + {len(work)} active, max interval {interval:.3f}s')
    return records


def micro(root):
    data = audit_device(root,'micro')
    assert data[0]['repeats']==200 and data[0]['warm']==20
    assert Counter(x['kind'] for x in data)==dict(setup=1,accuracy=30,timing=144)
    errors=[]
    for layout in ('NHD','HND'):
        for case in ('boundary','single','equal','mixed','long'):
            med=[]
            lengths=set()
            for mode in ('vllm_fa2','broadcast','dot'):
                rows=[x for x in data[1:] if (x['layout'],x['case'],x['mode'])==(layout,case,mode)]
                acc,=[x for x in rows if x['kind']=='accuracy']
                lengths.add(tuple(acc['lens']))
                errors.append(acc['max_err'])
                assert 0 <= acc['max_err'] <= .012
                if case!='boundary':
                    times=[x for x in rows if x['kind']=='timing']
                    assert sorted(x['round'] for x in times)==list(range(1,7))
                    assert all(x['us']>0 for x in times)
                    med.append(median(x['us'] for x in times))
            assert len(lengths)==1
            if med:
                print(layout, case, 'FA2, broadcast, dot (us):', *(f'{t:.4f}' for t in med))
    print(f'max FP64 deviation across {len(errors)} checks: {max(errors):.7f}')


def compare(root, tag):
    data=audit_device(root,tag)
    modes=('vllm_fa2','dot') if tag=='counter' else ('stock','dot','broadcast')
    n=8 if tag=='counter' else 6
    digest=sha256((HERE/'independent-prompts.json').read_bytes()).hexdigest()
    requests=json.loads((HERE/'independent-prompts.json').read_bytes())
    assert [len(r['input_ids']) for r in requests]==[1024,987,950,913]
    seen={}
    for r in data:
        i, mode=r['round'],r['mode']
        assert r['kind']==('warm' if i==0 else 'measure')
        assert r['input_sha256']==digest and mode in modes and 0<=i<=n
        assert (i,mode) not in seen
        assert len(r['ids'])==4 and all(len(q)==65 for q in r['ids'])
        assert len(r['steps_ns'])==64
        assert all(0 < x < y for x,y in zip(r['steps_ns'],r['steps_ns'][1:]))
        assert r['steps_ns'][-1]<=r['elapsed_ms']*1e6
        assert abs((r['stop']-r['begin'])*1000-r['elapsed_ms'])<5
        assert math.isclose(256000/r['elapsed_ms'],r['tokens_s'])
        if tag=='graph':
            assert r['replays']==64 and r['captured']==dict(dot=36,broadcast=36)
        else:
            assert r['calls']==(0 if mode=='stock' else 2304)
            assert r['fa_version']==2 and r['kv_stride']==[32768,256,2048,1]
        seen[i,mode]=r
    assert len(seen)==(n+1)*len(modes)
    for i in range(1,n+1):
        j=(i-1)//2 if len(modes)==3 else 0
        order=modes[j:]+modes[:j]
        assert tuple(r['mode'] for r in data if r['round']==i)==(order if i%2 else order[::-1])
    for mode in modes:
        values=[seen[i,mode]['tokens_s'] for i in range(1,n+1)]
        print(f'{mode} token/s {median(values):.2f} [{min(values):.2f}, {max(values):.2f}]')
        if mode=='dot':
            continue
        delta=[]
        forks=[]
        for i in range(1,n+1):
            a,b=seen[i,mode],seen[i,'dot']
            delta.append(100*(b['tokens_s']/a['tokens_s']-1))
            for seq,(aa,bb) in enumerate(zip(a['ids'],b['ids'])):
                assert aa[0]==bb[0]
                pos=next((k for k in range(1,65) if aa[k]!=bb[k]),None)
                if pos is not None:
                    forks.append((i,seq,pos))
        print(f'  dot vs {mode}: {median(delta):+.2f}% [{min(delta):+.2f}, {max(delta):+.2f}] '
              f'wins {sum(x>0 for x in delta)}/{n}, identical outputs {4*n-len(forks)}/{4*n}, '
              f'first difference (round, row, step) {forks[:1]}')
    return seen


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions must be enabled')
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path,nargs='?',default=HERE/'evidence')
    root=parser.parse_args().root
    micro(root)
    compare(root,'counter')
    compare(root,'eager')
    compare(root,'graph')
