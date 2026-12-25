"""Recompute quality, size and solver costs from unrounded, per-window sums."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics as stats

ROOT=Path(__file__).resolve().parent
MODES=("bf16","fp8","rtn","gptq")
SHAPES={
    "self_attn.q_proj":(4096,2560),"self_attn.k_proj":(1024,2560),
    "self_attn.v_proj":(1024,2560),"self_attn.o_proj":(2560,4096),
    "mlp.gate_proj":(9728,2560),"mlp.up_proj":(9728,2560),"mlp.down_proj":(2560,9728),
}


def read(folder,name):
    return json.loads((folder/name).read_bytes())


def rel(err,energy):
    assert err>=0 and energy>0 and math.isfinite(err) and math.isfinite(energy)
    return math.sqrt(err/energy)


def monitor(folder):
    raw=[json.loads(line) for line in (folder/"monitor.jsonl").read_bytes().splitlines()]
    assert raw[0]['phase']=='config'
    assert raw[-1]['phase']=='exit' and raw[-1]['rc']==0 and not raw[-1]['reason']
    g=next(r for r in raw if r['phase']=='launch')['group']
    assert len(g)==1
    key=str(g[0])
    baseline=[r for r in raw if r['phase']=='baseline']
    run=[r for r in raw if r['phase']=='run']
    assert all(r['cards'][key]['gpu']==0 and not r['cards'][key]['pid_bytes']
               and r['cards'][key]['used']<1024**3 for r in baseline)
    quiet=baseline[-1]['mono']-baseline[0]['mono']
    assert quiet>=15 and not any(r["cards"][key]["outside"] for r in run)
    assert any(r['cards'][key]['pid_bytes'] for r in run)
    assert not raw[-1]['cards'][key]['pid_bytes']
    return dict(baseline=len(baseline),idle_s=quiet,runtime=len(run),outside=0,
                driver=raw[0]['driver'],max_gap=max(v['mono']-u['mono'] for u,v in zip(run,run[1:])))


def check(folder):
    plan=read(folder,"plan.json")
    assert (plan['model'],plan['bits'],plan['group_size'],plan['damping'])==("Qwen3-4B",4,128,.01)
    assert plan['symmetric'] and not plan['desc_act'] and plan['matmul']=='highest'
    assert plan['activation']=='bfloat16' and plan['attention']=='sdpa'
    assert set(plan['scripts'])=={'data.py','solver.py','model.py','quantize.py'}
    for p,h in plan["scripts"].items():
        assert hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,p
    data=plan['data']
    assert data['width']==256
    for p,n,sha in [('train',64,"57342b9d1c7283662b023c5c8f0c8c498e934f110836fa20082ca8752d4c93a2"),
                    ('test',32,"2067bb6e003a6e2f350083f609252563d90fa7e90f483f10034440adc95b22a8")]:
        starts=data[p]['starts']
        assert data[p]['ids_sha256']==sha and len(starts)==n and min(starts)>=0
        assert starts[-1]+256<=data[p]['length'] and all(b-a>=256 for a,b in zip(starts,starts[1:]))
    checks=read(folder,"checkpoints.json")
    sizes={kind:sum(v['bytes'] for v in checks[kind].values()) for kind in MODES}
    assert [checks['bf16'][f]['sha256'] for f in sorted(checks['bf16'])]==[
        '328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223',
        '6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5',
        'e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1']
    assert sizes["gptq"]==sizes["rtn"]<sizes["fp8"]<sizes["bf16"]
    assert checks['gptq']!=checks['rtn']
    cv=read(folder,"conversion.json")
    q=read(folder,"quality.json")
    assert len(cv["layers"])==len(q["layers"])==36
    layers=[]
    groups=[]
    weights=[]
    for i,(conv,meas) in enumerate(zip(cv["layers"],q["layers"])):
        assert i==conv['layer']==meas['layer'] and len(conv['groups'])==4
        expected=dict(SHAPES)
        for group in conv['groups']:
            assert group['obs']==16384 and group['ridge']>0
            groups.append(group)
            for record in group["projections"]:
                name=record['key']
                prefix=f"model.layers.{i}."
                assert name.startswith(prefix) and expected.pop(name[len(prefix):])==(record['n'],record['k'])
                assert 0<=record['changed']<=record['n']*record['k']
                weights.append(record)
        assert not expected
        for a in MODES[1:]:
            values=meas['arms'][a]
            layers.append(dict(layer=i,arm=a,local=rel(values['local_err2'],meas['energy']),
                               cumulative=rel(values['prefix_err2'],meas['energy'])))
    assert len(weights)==252 and len(groups)==144
    count=sum(r['n']*r['k'] for r in weights)
    unquantized=2*(151936*2560+2560+36*(2*2560+2*128))
    payload=unquantized+count//2+count//128*2+count//128//8*4
    for a in ('gptq','rtn'):
        assert cv['sizes'][a]['tensor_bytes']==payload and cv['sizes'][a]['file_bytes']==sizes[a]
    assert 2*count+unquantized==8044936192
    costs={k:sum(g[k] for g in groups) for k in ('rtn_s','gptq_s','factor_s','pack_checks_s')}
    assert cv['conversion_s']>=sum(costs.values())>0
    scores={}
    windows=[]
    assert set(q['documents'])==set(MODES)
    for arm in MODES:
        results=q['documents'][arm]
        assert len(results)==32
        for i,(nll,kl,correct,same) in enumerate(results):
            assert math.isfinite(nll) and math.isfinite(kl) and nll>=0 and kl>=-1e-4
            assert int(correct)==correct and int(same)==same and 0<=correct<=255 and 0<=same<=255
            windows.append(dict(arm=arm,index=i,nll=nll/255,ppl=math.exp(nll/255),kl=kl/255,
                                matched_truth=int(correct),matched_teacher=int(same)))
        nll,kl,correct,same=[sum(col) for col in zip(*results)]
        n=32*255
        scores[arm]=dict(bytes=sizes[arm],nll=nll/n,ppl=math.exp(nll/n),kl=kl/n,
                         matched_truth=int(correct),matched_teacher=int(same),positions=n,
                         saved_fraction=1-sizes[arm]/sizes['bf16'])
        if arm!='bf16':
            local=[r['local'] for r in layers if r['arm']==arm]
            acc=[r['cumulative'] for r in layers if r['arm']==arm]
            scores[arm].update(median_local=stats.median(local),final_cumulative=acc[-1])
        if arm in ('rtn','gptq'):
            scores[arm]['weight_rel_l2']=rel(sum(w[arm+'_err2'] for w in weights),
                                             sum(w['weight2'] for w in weights))
    assert scores['bf16']['matched_teacher']==n and scores['bf16']['kl']==0
    delta=[(g[0]-r[0])/255 for g,r in zip(q['documents']['gptq'],q['documents']['rtn'])]
    layer_wins=sum(g['arms']['gptq']['local_err2']<g['arms']['rtn']['local_err2'] for g in q['layers'])
    acc_wins=sum(g['arms']['gptq']['prefix_err2']<g['arms']['rtn']['prefix_err2'] for g in q['layers'])
    result=dict(scores=scores,conversion_s=cv['conversion_s'],peak_bytes=cv['peak_bytes'],
                changed=sum(w['changed'] for w in weights),quantized=count,solver_times=costs,
                save_s={k:d['save_s'] for k,d in cv['sizes'].items()},assessment_s=q['seconds'],
                ppl_vs_rtn=scores['gptq']['ppl']/scores['rtn']['ppl']-1,
                ppl_vs_bf16=scores['gptq']['ppl']/scores['bf16']['ppl']-1,
                delta_nll_mean=stats.mean(delta),delta_nll_median=stats.median(delta),
                delta_nll_min=min(delta),delta_nll_max=max(delta),windows_lower=sum(x<0 for x in delta),
                local_layers_lower=layer_wins,cumulative_layers_lower=acc_wins)
    return result,windows,layers


def encode(rows):
    dest=io.StringIO(newline='')
    w=csv.DictWriter(dest,rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows({k:round(x,8) if isinstance(x,float) else x for k,x in row.items()} for row in rows)
    return dest.getvalue()


def main():
    if not __debug__:
        raise ValueError('Run without -O')
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path,nargs='?',default=ROOT/'evidence')
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    path=args.directory
    result,windows,layers=check(path)
    if (path/'monitor.jsonl').exists():
        ms=monitor(path)
        print('Monitoring',ms)
        if args.write:
            (path/"monitor_summary.json").write_bytes((json.dumps(ms,indent=2)+"\n").encode())
    else:
        ms=read(path,'monitor_summary.json')
        assert ms['idle_s']>=15 and ms['outside']==0 and ms['runtime']>0
    for k,rows in [('windows',windows),('layers',layers)]:
        output=path/(k+'.csv')
        body=encode(rows)
        if args.write:
            output.write_bytes(body.encode())
        else:
            assert output.read_text(encoding='utf8')==body
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
