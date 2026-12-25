"""Validate archived JSONL and recompute the matched WikiText and timing tables (stdlib)."""
import argparse
import csv
import gzip
import json
import math
import random
import statistics as stats
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from workload import BATCHES, STEPS, KV_TOKENS, grid, inputs, fingerprint

SHAPES = [(1,512),(4,512),(4,4096),(16,4096)]
ORDER = ['bf16-bf16','bf16-fp8','bf16-int8','bf16-int4','fp8-bf16','gptq-bf16','gptq-int8']
SIDE = {'bf16':256, 'fp8':132, 'int8':132, 'int4':68}
GiB = 1024**3


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def check_monitor(run):
    rows=jsonl(run/'monitor.jsonl')
    start, end = rows[0],rows[-1]
    assert start['phase']=='config' and end['phase']=='exit'
    assert not end['reason'] and end['rc']==0, end
    base=[x for x in rows if x['phase']=='baseline']
    samples=[x for x in rows if x['phase']=='run']
    launch,=[x for x in rows if x['phase']=='launch']
    gpu,=map(str,launch['group'])
    assert samples and base[-1]['mono']-base[0]['mono']>=15
    assert all(x['cards'][gpu]['gpu']==0 and not x['cards'][gpu]['pid_bytes']
               and x['cards'][gpu]['used']<GiB for x in base)
    assert all(not x['cards'][gpu]['outside'] for x in samples+[end])
    gaps=[b['mono']-a['mono'] for a,b in zip(samples,samples[1:])]
    print(run.name,len(base),'baseline',len(samples),'run',round(stats.median(gaps),3),
          'median gap s',round(max(gaps),3),'max gap s',start['devices'][gpu])
    return start['uuids'][gpu],launch['t'],end['t']


def collect(roots):
    records=[]
    gpu=None
    for root in roots:
        key,begin,end=check_monitor(root)
        assert gpu is None or key==gpu
        gpu=key
        for path in sorted(list(root.glob("*/raw.jsonl"))+list(root.glob("*/long.jsonl"))):
            for x in jsonl(path):
                assert x['arm']==path.parent.name
                if 'start' in x:
                    assert begin<=x['start']<x['end']<=end
                for k in ('time','start','end'):
                    x.pop(k,None)
                records.append(x)
    return records


def text_ids():
    return (HERE/'prompts.sha256').read_text(encoding='ascii').splitlines()


def compact(records):
    """Keep the 255 scored targets, timing events and lengths, no output IDs."""
    for row in records:
        if row['kind'] in ('warm','prime'):
            continue
        r = dict(row)
        if r['kind'] == 'long':
            assert len(r['nll']) == 4095
            r['nll'] = r['nll'][-255:]
            r['skipped'] = 3840
        if r['kind'] == 'grid':
            r['lengths'] = [len(x) for x in r.pop('ids')]
        yield r


def quality(rows,kind,ids):
    chosen=[r for r in rows if r['kind']==kind]
    assert [x['prompt'] for x in chosen]==ids and len(set(ids))==32
    totals=[]
    for i,x in enumerate(chosen):
        nll=x['nll']
        skipped=x.get('skipped',0)
        if skipped:
            assert kind=='long' and skipped==3840
        assert len(nll)+skipped==(4095 if kind=='long' else 255)
        assert all(v>=0 and math.isfinite(v) for v in nll) and x['i']==i
        if kind=='teacher':
            assert x['tokens_checked']==255
        if kind=='long':
            assert x['steps']==4
        totals.append(math.fsum(nll[-255:]))
    return totals


def metrics(g):
    n,b=g['n'],g['b']
    assert fingerprint(inputs(b,n,g['r']))==g['inp']
    lengths=[len(x) for x in g['ids']] if 'ids' in g else g['lengths']
    assert len(g['events_ns'])==len(lengths)==b
    assert max(x[-1] for x in g['events_ns'])<=g['ns']
    assert b*(n+STEPS)<=KV_TOKENS
    for t,length in zip(g['events_ns'],lengths):
        assert len(t)==length==STEPS and t[0]>0
        assert all(x<y for x,y in zip(t,t[1:]))
    # Each stream contributes an individual time per generated token.
    tpot=[(v[-1]-v[0])/1e6/(STEPS-1) for v in g['events_ns']]
    ready=max(v[0] for v in g['events_ns'])
    active=[t for v in g['events_ns'] for t in v if t>ready]
    return dict(arm=g['arm'],b=b,n=n,r=g['r'],tokens=b*STEPS,ns=g['ns'],
        tps=b*STEPS*1e9/g['ns'],mean_ttft_ms=stats.mean(v[0]/1e6 for v in g['events_ns']),
        all_ready_ms=ready/1e6,tail_ms=(g['ns']-ready)/1e6,
        tail_steps=len(set(active)),tail_tokens=len(active),
        mean_tpot_ms=stats.mean(tpot),peak_alloc_gib=g['peak_alloc']/GiB,
        engine_steps=g['engine_steps'])


def speed(cells):
    return 1e9*sum(row['tokens'] for row in cells)/sum(row['ns'] for row in cells)


def ppl(nll):
    return math.exp(math.fsum(nll)/(len(nll)*255))


def paired_range(x,y):
    """Descriptive paired bootstrap of PPL change, sampling whole text windows."""
    assert len(x)==len(y)==32
    rng=random.Random(9347)
    differences=[(a-b)/255 for a,b in zip(x,y)]
    if not any(differences):
        return 0.,0.
    draws=sorted(sum(rng.choices(differences,k=32))/32 for _ in range(10000))
    return 100*math.expm1(draws[249]),100*math.expm1(draws[9749])


def tabulate(records):
    assert {x['arm'] for x in records}==set(ORDER)
    ids=text_ids()
    totals={}
    long_ids=None
    cells=[]
    summary=[]
    rounds=[]
    byshape=[]
    all_long=any(r['kind']=='long' for r in records)
    for arm in ORDER:
        rows=[r for r in records if r['arm']==arm]
        w,k=arm.split('-')
        dtype='auto' if k=='bf16' else k+'_per_token_head'
        pool=KV_TOKENS*36*8*2*SIDE[k]
        configs=[r for r in rows if r['kind']=='config']
        assert len(configs)==sum(x['kind']=='done' for x in rows)==1+int(all_long)
        for cfg in configs:
            a=cfg['args']
            assert a['kv_cache_dtype']==dtype and a['kv_cache_memory_bytes']==pool
            assert a['attention_config']['backend']=='TRITON_ATTN'
            assert (a['seed'],a['max_num_seqs'],a['dtype'],a['block_size'])==(9347,32,'bfloat16',16)
            assert not a['enable_prefix_caching'] and a['max_num_batched_tokens']==(1024 if a['enforce_eager'] else 4096)
        info,=[x for x in rows if x['kind']=='layers']
        assert len(info['layers'])==36 and len(info['proj'])==144
        assert all(x['impl']=='TritonAttentionImpl' and x['cache']==dtype and
                   x['query_quant']=='NoneType' for x in info['layers'])
        methods={tuple(x) for x in info['proj']}
        assert len(methods)==1
        assert {'bf16':'UnquantizedLinearMethod','gptq':'MarlinLinearKernel','fp8':'MarlinFP8ScaledMMLinearKernel'}[w] in next(iter(methods)), methods
        if all_long:
            hashes=[x['full'] for x in rows if x['kind']=='long']
            if long_ids is None: long_ids=hashes
            assert hashes==long_ids and len(set(hashes))==32
            bound,=[r for r in rows if r['kind']=='bound']
            assert len(bound['layers'])==36 and sum(x['bytes'] for x in bound['layers'])==pool
            assert all(x['impl']=='TritonAttentionImpl' and x['cache']==dtype and x['q']=='NoneType'
                       for x in bound['layers'])
        raw=[x for x in rows if x['kind']=='grid']
        assert [(g['r'],g['b'],g['n']) for g in raw]==[
            (r,b,n) for r in (1,2,3) for b,n in grid(r) if (b,n) in SHAPES]
        cc=list(map(metrics,raw))
        cells.extend(cc)
        tps=speed(cc)
        result=dict(arm=arm,kv_kib=pool/1024/KV_TOKENS,pool_gib=pool/GiB,
            torch_peak_gib=max(x['peak_alloc_gib'] for x in cc),tps=tps,
            pct=100*(tps/summary[0]['tps']-1) if summary else 0.)
        for name in ['teacher','prompt']+(['long'] if all_long else []):
            values=quality(rows,name,ids)
            totals[arm,name]=values
            result[name+'_ppl']=ppl(values)
            base=totals[ORDER[0],name]
            result[name+'_pct']=100*(ppl(values)/ppl(base)-1)
            result[name+'_wins']=sum(v<u for v,u in zip(values,base))
            result[name+'_lo'],result[name+'_hi']=paired_range(values,base)
        for b,n in SHAPES:
            sub=[x for x in cc if (x['b'],x['n'])==(b,n)]
            byshape.append(dict(arm=arm,b=b,n=n,tps=speed(sub),
                tps_min=min(x['tps'] for x in sub),tps_max=max(x['tps'] for x in sub),
                all_ready_ms=stats.mean(x['all_ready_ms'] for x in sub),
                tail_ms=stats.mean(x['tail_ms'] for x in sub),
                mean_ttft_ms=stats.mean(x['mean_ttft_ms'] for x in sub),
                mean_tpot_ms=stats.mean(x['mean_tpot_ms'] for x in sub)))
        for r in (1,2,3):
            group=[x for x in cc if x['r']==r]
            rounds.append(dict(arm=arm,r=r,output=sum(x['tokens'] for x in group),
                               wall_s=sum(x['ns'] for x in group)/1e9,tps=speed(group)))
        summary.append(result)
    bytext=[dict(arm=arm,kind=kind,i=i,sha=ids[i],nll=v)
            for (arm,kind),vs in totals.items() for i,v in enumerate(vs)]
    return dict(summary=summary,cells=cells,rounds=rounds,shapes=byshape,windows=bytext)


def main():
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs',type=Path,nargs='+')
    parser.add_argument('--dest',type=Path)
    parser.add_argument('--archive',type=Path,default=HERE/'evidence.jsonl.gz')
    a=parser.parse_args()
    if a.runs:
        data=collect(a.runs)
    else:
        data=[json.loads(x) for x in gzip.decompress(a.archive.read_bytes()).splitlines()]
    tables=tabulate(data)
    if a.runs:
        data=list(compact(data))
        assert tabulate(data)==tables
        content=b''.join(json.dumps(x,allow_nan=False,separators=(',',':')).encode()+b'\n' for x in data)
        with a.archive.open('xb') as f:
            f.write(gzip.compress(content,mtime=0))
    for row in tables['summary']:
        print(row['arm'], ' '.join('%s=%.4f'%(k,v) for k,v in row.items()
                                if k in ('torch_peak_gib','tps','pct') or k.endswith('_ppl')))
    if not a.runs and a.archive == HERE/'evidence.jsonl.gz':
        baseline=tables['summary'][0]
        joint=tables['summary'][-1]
        for metric, expected in [
                ('torch_peak_gib', (18.04, 8.08)),
                ('tps', (222.31, 273.74)),
                ('pct', (0., 23.13))]:
            assert tuple(round(r[metric],2) for r in (baseline,joint))==expected
        assert tuple(round(r['teacher_ppl'],3) for r in (baseline,joint))==(26.042,27.226)
        assert tuple(round(r['long_ppl'],3) for r in (baseline,joint))==(12.773,13.248)
    if a.dest:
        a.dest.mkdir(parents=True,exist_ok=True)
        for name,rows in tables.items():
            with (a.dest/(name+'.csv')).open('w',newline='',encoding='utf8') as dst:
                w=csv.DictWriter(dst,fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)

if __name__=='__main__':
    main()
