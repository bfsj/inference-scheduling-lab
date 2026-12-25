"""CPU-only audit. Match native metrics, logical positions, FIFO waits and SSE IDs."""
import csv
import json
import math
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import sys
from kv_rules import ARMS,PAGE,BLOCKS,duplicate,allowed,victim_order,REPS,SCENES


def read(path):
    return json.loads(path.read_bytes())


def dump(path,items):
    if not items:return
    with path.open('w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(items[0]))
        out.writeheader();out.writerows(items)


def p95(xs):
    return sorted(xs)[math.ceil(len(xs)*.95)-1]


def metric(doc,name):
    x=doc['before'].get('values',{});y=doc['after'].get('values',{})
    if name in y and name in x:return int(y[name]-x[name])
    return ''


def client(rows,qs):
    assert [r['id'] for r in rows]==[q['id'] for q in qs]
    records={}
    for row,q in zip(rows,qs):
        tokens=[t for _,l in row['events'] for t in l]
        assert len(tokens)==q['max_tokens']==row['usage']['completion_tokens']
        assert row['usage']['prompt_tokens']==len(q['token_ids'])
        events=[e[0] for e in row['events']]
        gap=max(b-a for a,b in zip(events,events[1:]))
        ttft=events[0]+row['lag']
        records[q['id']]=dict(input=len(q['token_ids']),output=len(tokens),arrival_ms=q['ms'],
            ttft=ttft,gap=gap,tpot=(events[-1]-events[0])/(len(tokens)-1),lag=row['lag'],
            passed=int(ttft<=250 and gap<=100),e2e=row['lag']+row['e2e'],tokens=tokens)
    return records


def audit(tr,expected,arm,evictions):
    high=defaultdict(int);redundant=Counter();allocated=Counter();lost=Counter();resume=Counter()
    ids={};denied=Counter();oldest=Counter();cost_changed=0;proposed=0
    for x in tr:
        cap=x['capacity']
        assert cap==BLOCKS-1 and x['arm']==arm
        assert 0<=x['free_after']<=cap
        order,need=victim_order(x['active'],cap)
        assert order==x['proposed_order'] and need==x['shortfall']
        count,stop=allowed(x['active'],x['waiting'],cap,16)
        if arm in ('admit','both'):
            assert stop==x['blocked']
            if stop:
                assert count==x['cap']
                proposed+=1
        else:assert x['blocked'] is None
        if x['denied']:denied[x['denied']]+=1
        assert sorted(z['id'] for z in x['preemptions'])==x['preempted']
        prev=[a['id'] for a in x['active']]
        for e in x['preemptions']:
            assert e['id'] in prev
            changed=e['id']!=prev[-1]
            if arm in ('cost','both'):
                assert e['id']==next(k for k in order if k in prev)
            else:assert not changed
            cost_changed+=int(changed)
            oldest[e['id']]+=int(e['id']==prev[0])
            evictions.append(dict(label=x['label'],seq=x['seq'],t=x['t'],fcfs=prev[-1],
                                  changed=int(changed),shortfall=need,**e))
            prev.remove(e['id']);lost[e['id']]+=1
        resume.update(x['resumed'])
        for rid,row in x['scheduled'].items():
            ids[rid]=True
            n=row['count']
            excess,high[rid]=duplicate(high[rid],row['start'],n)
            assert excess==row['recomputed']
            redundant[rid]+=excess
            allocated[rid]+=n
    assert len(ids)==len(expected)
    details={}
    for i,row in expected.items():
        rid,=[j for j in ids if f'-n{i}-x' in j]
        expected_unique=row['input']+row['output']-1
        assert allocated[rid]==high[rid]+redundant[rid]
        assert high[rid]>=expected_unique
        details[i]=dict(preemptions=lost[rid],resumptions=resume[rid],scheduled=allocated[rid],
                        repeated=redundant[rid],unique_extra=high[rid]-expected_unique,
                        protected_wait_steps=denied[rid],oldest_evicted=oldest[rid])
    return details,dict(steps=len(tr),peak_pages=cap-min(x['free_after'] for x in tr),
        cap_plans=proposed,denied_steps=sum(denied.values()),victim_changes=cost_changed,
        scheduled=sum(allocated.values()),repeated=sum(redundant.values()),
        peak_preemptions=max(lost.values(),default=0),resumptions=sum(resume.values()),
        intervals_us=median([x['plan_us'] for x in tr]))


def main(root):
    cfg=read(root/'plan.json')
    assert cfg['reps']==REPS
    traces=defaultdict(list)
    with (root/'custom/steps.jsonl').open(encoding='utf8') as f:
        for line in f:
            x=json.loads(line)
            if x['label'].startswith('r'):traces[x['label']].append(x)
    users=[];windows=[];evictions=[];pairs=[]
    for scene in SCENES:
        for r in range(1,REPS+1):
            ref={};paired={}
            for arm in ('native',*ARMS):
                label=f'r{r}-{arm}-{scene}'
                doc=read(root/('native' if arm=='native' else 'custom')/(label+'.json'))
                vals=client(doc['rows'],cfg['scenes'][scene])
                ref[arm]=vals
                n=len(vals)
                counter=metric(doc,'vllm:num_preemptions_total')
                hsum=metric(doc,'vllm:request_num_preemptions_sum')
                hcount=metric(doc,'vllm:request_num_preemptions_count')
                if arm=='native':
                    details={i:dict(preemptions='',resumptions='',scheduled='',repeated='',unique_extra='',
                                    protected_wait_steps='',oldest_evicted='') for i in vals}
                    met=dict(steps='',peak_pages='',cap_plans='',denied_steps='',victim_changes='',
                        scheduled='',repeated='',peak_preemptions='',resumptions='',intervals_us='')
                    npre=hsum if hcount==n and hsum!='' else counter
                else:
                    details,met=audit(traces[label],vals,arm,evictions)
                    npre=sum(z['preemptions'] for z in details.values())
                wall=max(x['arrival_ms']+x['e2e'] for x in vals.values())
                ok=sum(x['passed'] for x in vals.values())
                rates=[x['output']/x['e2e'] for x in vals.values()]
                fidx=sum(rates)**2/(n*sum(t*t for t in rates))
                same=slower=0;ratios=[]
                for i,x in vals.items():
                    b=ref['native'][i]
                    split=next((p+1 for p,(u,v) in enumerate(zip(b['tokens'],x['tokens'])) if u!=v),0)
                    ratios.append(x['e2e']/b['e2e'])
                    same+=int(not split)
                    slower+=int(x['e2e']>1.1*b['e2e'])
                    users.append(dict(scene=scene,arm=arm,rep=r,id=i,**{k:v for k,v in x.items() if k!='tokens'},
                          **details[i],first_diff=split,relative_native=x['e2e']/b['e2e']))
                row=dict(scene=scene,arm=arm,rep=r,count=n,passed=ok,pass_pct=100*ok/n,
                         ttft_only=sum(x['ttft']>250 and x['gap']<=100 for x in vals.values()),
                         gap_only=sum(x['ttft']<=250 and x['gap']>100 for x in vals.values()),
                         both_failed=sum(x['ttft']>250 and x['gap']>100 for x in vals.values()),
                         wall_ms=wall,output_tps=sum(x['output'] for x in vals.values())*1000/wall,
                         goodput=1000*ok/wall,jain=fidx,max_slowdown=max(ratios),over10=slower,exact=same,
                         ttft95=p95([x['ttft'] for x in vals.values()]),gap95=p95([x['gap'] for x in vals.values()]),
                         tpot95=p95([x['tpot'] for x in vals.values()]),e2e95=p95([x['e2e'] for x in vals.values()]),
                         lag=max(x['lag'] for x in vals.values()),preemptions=npre,metric_counter=counter,
                         hist_sum=hsum,hist_count=hcount,**met)
                windows.append(row)
                paired[arm]=row
            for a in ARMS:
                for b in ('native','observe','watermark','admit','cost'):
                    if a==b:continue
                    x,y=paired[a],paired[b]
                    pairs.append(dict(scene=scene,arm=a,reference=b,rep=r,
                        tps_pct=100*(x['output_tps']/y['output_tps']-1),
                        **{k+'_delta':x[k]-y[k] if x[k]!='' and y[k]!='' else ''
                           for k in ('ttft95','gap95','tpot95','e2e95','passed','goodput','preemptions','repeated','jain')},
                        max_user_slowdown=max(ref[a][i]['e2e']/ref[b][i]['e2e'] for i in ref[a]),
                        exact=sum(ref[a][i]['tokens']==ref[b][i]['tokens'] for i in ref[a])))
    dump(root/'users.csv',users);dump(root/'evictions.csv',evictions)
    dump(root/'windows.csv',windows);dump(root/'pairs.csv',pairs)
    summary=[]
    for s in SCENES:
        print(s,' | tps ttft95 gap95 goodput | passed/arrived preemptions repeats changed victims')
        for a in ('native',*ARMS):
            rs=[x for x in windows if x['arm']==a and x['scene']==s]
            def agg(key,fun):
                vals=[x[key] for x in rs]
                return round(fun(vals),4) if '' not in vals else ''
            line=dict(scene=s,arm=a,
                 **{k:agg(k,median) for k in ('output_tps','ttft95','gap95','goodput','tpot95','e2e95','jain')},
                 **{k:agg(k,sum) for k in ('count','passed','preemptions','repeated','victim_changes',
                               'denied_steps','over10','exact','resumptions')},
                 **{k:agg(k,max) for k in ('peak_preemptions','max_slowdown','lag')})
            summary.append(line)
            print(a,*(line[k] for k in ('output_tps','ttft95','gap95','goodput','passed','count',
                                       'preemptions','repeated','victim_changes')))
    dump(root/'summary.csv',summary)
    if not evictions:
        raise RuntimeError('no effective GPU preemption in any observer window')


if __name__=='__main__':main(Path(sys.argv[1]))
