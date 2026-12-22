"""Recheck paired heterogeneous batches. Python 3.11+, standard library."""
import argparse
import csv
import gzip
from pathlib import Path
from plan import *

ROOT=Path(__file__).resolve().parent


def compare(graph, reference):
    diff=[i for i,(a,b) in enumerate(zip(graph,reference,strict=True),1) if a!=b]
    return (diff[0] if diff else 0,len(diff))


def page_check(sample,step,actual,capacity,prev=None):
    assert sample['step']==step
    assert sample['lengths']==[m+step for m in actual]
    live=set()
    for j,(n,pages) in enumerate(zip(sample['lengths'],sample['pages'],strict=True)):
        assert len(pages)==(n+15)//16
        assert min(pages)>0 and max(pages)<capacity
        assert len(set(pages))==len(pages) and live.isdisjoint(pages)
        if prev:
            earlier=prev['pages'][j]
            assert pages[:len(earlier)]==earlier
        live.update(pages)


def review(directory):
    rows=[json.loads(s) for s in (directory/'data.jsonl').read_text(encoding='utf8').splitlines()]
    start,init=rows[:2]
    assert start['kind']=='startup' and start['model']=='Qwen3-4B'
    assert start['vllm'].split('+')[0]=='0.32.0'
    assert start['model_sha']==hashlib.sha256((ROOT/'model.core.sha256').read_bytes()).hexdigest()
    settings=start['settings']
    for k,v in dict(max_model_len=4224,max_num_seqs=4,dtype='bfloat16',
                    max_num_batched_tokens=8192,seed=107,async_scheduling=False,
                    enable_prefix_caching=False,long_prefill_token_threshold=0,
                    long_prefill_token_threshold_adaptive=False,block_size=16,tensor_parallel_size=1).items():
        assert settings[k]==v,(k,v)
    assert settings['compilation_config']['cudagraph_mode']=='FULL_DECODE_ONLY'
    assert settings['compilation_config']['cudagraph_capture_sizes']==[4]
    assert init['kind']=='init' and init['layers']=={'4':36}
    md=init['info']['4']
    assert md['dtype']=='torch.bfloat16' and md['fa_version']==2 and md['splits']==17
    assert md['table_shape'][0]==4 and md['table_shape'][1]>=264
    assert md['max_seq_len']==4224
    cap=md['kv_shape'][0]
    prompts=json.loads(gzip.decompress((ROOT/'inputs.json.gz').read_bytes()))
    assert fingerprint(prompts)==start['inputs_sha']=='30583e2812f623603f5c101c81764e07d6b2be1e382ff778ba5772603a9d35bd'
    assert len(prompts)==27 and len({fingerprint(x) for p in prompts.values() for x in p})==108
    it=iter(rows[2:])
    pairs=[]
    comparisons=[]
    prior=init['t']
    for phase,n,shape,order in schedule():
        prompt=prompts[key(shape,n)]
        lens=list(CONTEXTS[shape])
        assert list(map(len,prompt))==lens
        runs={}
        for arm in order:
            x=next(it)
            assert x['kind']=='batch' and x['shape']==shape and x['phase']==phase
            assert x['n']==n and x['arm']==arm and x['batch']==4 and x['inputs']==fingerprint(prompt)
            assert prior<=x['pre_start']<x['begin']<x['end']<=x['t']
            prior=x['t']
            assert x['pre_steps']==1 and x['actual_lens']==lens and x['first_elapsed']>0
            assert x['first_elapsed']*1e-9<=x['begin']-x['pre_start']+.005
            assert x['replays'][arm]==sum(x['replays'].values())==STEPS
            assert abs((x['end']-x['begin'])-x['elapsed']/1e9)<.005
            assert len(x['spans'])==64 and 0<x['spans'][0]<x['spans'][-1]<=x['elapsed']
            assert all(i<j for i,j in zip(x['spans'],x['spans'][1:]))
            assert x['tokens_s']==4*STEPS*1e9/x['elapsed']
            assert len(x['ids'])==4 and all(len(t)==65 for t in x['ids'])
            assert len(x['trace'])==(STEPS if phase=='warm' else 0)
            prev=None
            for step,t in enumerate(x['trace'],1):
                page_check(t,step,lens,cap,prev)
                prev=t
            if prev:
                assert x['tail']==prev
            page_check(x['tail'],64,lens,cap)
            runs[arm]=x
        a,b=runs['stock'],runs['dot']
        for j,(direct,test) in enumerate(zip(a['ids'],b['ids'],strict=True)):
            fork,diff=compare(test,direct)
            comparisons.append(dict(shape=shape,phase=phase,n=n,row=j,length=lens[j],
                first_fork=fork,differences=diff,stock_token=direct[fork-1] if fork else '',
                dot_token=test[fork-1] if fork else ''))
        if phase=='test':
            pairs.append(dict(shape=shape,n=n,first_arm=order[0],
                stock_first_ms=a['first_elapsed']/1e6,dot_first_ms=b['first_elapsed']/1e6,
                stock_decode_ns=a['elapsed'],dot_decode_ns=b['elapsed'],
                stock_tps=a['tokens_s'],dot_tps=b['tokens_s'],
                pct=(a['elapsed']/b['elapsed']-1)*100))
    assert next(it)['kind']=='finished' and next(it,None) is None
    return pairs,comparisons


def report(pairs,comparisons):
    out=[]
    for k in (*CONTEXTS,'all'):
        rows=[x for x in pairs if x['shape']==k or k=='all']
        cases=[x for x in comparisons if x['phase']=='test' and (x['shape']==k or k=='all')]
        rates=[]
        n_tokens=256*(3 if k=='all' else 1)
        for i in range(1,TEST_PAIRS+1):
            g=[x for x in rows if x['n']==i]
            assert len(g)==n_tokens//256
            stock,dot=[n_tokens*1e9/sum(x[arm+'_decode_ns'] for x in g) for arm in ARMS]
            rates.append((stock,dot,(dot/stock-1)*100))
        a,b,p=zip(*rates,strict=True)
        out.append(dict(shape=k,stock=median(a),dot=median(b),pct=median(p),low=min(p),high=max(p),
            wins=sum(v>0 for v in p),stock_first=median(x['stock_first_ms'] for x in rows),
            dot_first=median(x['dot_first_ms'] for x in rows),n=len(cases),
            first_same=sum(x['first_fork']!=1 for x in cases),exact=sum(x['first_fork']==0 for x in cases),
            positions=sum(65-x['differences'] for x in cases),total=65*len(cases)))
    return out


def main():
    if not __debug__: raise ValueError("Do not use optimized mode")
    p=argparse.ArgumentParser()
    p.add_argument("directory",nargs="?",type=Path,default=ROOT/'results')
    opts=p.parse_args()
    pairs,cases=review(opts.directory)
    cells=report(pairs,cases)
    for k,rows in [('pairs',pairs),('sequences',cases),('summary',cells)]:
        with (opts.directory/(k+'.csv')).open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,rows[0]); w.writeheader(); w.writerows(rows)
    for x in cells: print(x)
    for x in cases:
        if x['first_fork']: print('Divergent',x)


if __name__=='__main__':
    main()
