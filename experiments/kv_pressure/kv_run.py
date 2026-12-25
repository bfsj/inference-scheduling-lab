"""vLLM loopback SSE, native plus the four ablations and stock watermark."""
import asyncio
from importlib.metadata import version,distribution
from pathlib import Path
import hashlib
import json
import os
import signal
import sys
import time

import aiohttp
from runtime import vllm_args, free_port, metadata, save, service
from workload import send
from kv_rules import PAGE,BLOCKS,SCENES,ARMS,REPS,cases

INPUTS=cases()


class TaggedSession:
    """Keep the existing client parser and correlate SSE with scheduled request IDs."""
    def __init__(self, session, label, rid):
        self.session = session
        self.tag = f'f-{label}-n{rid}-x'

    def post(self, url, **kwargs):
        return self.session.post(url,headers={'X-Request-Id':self.tag},**kwargs)


def stop(*_):
    raise KeyboardInterrupt


async def counters(session,url):
    async with session.get(url+'/metrics') as r:
        if r.status!=200:
            return dict(ts=time.time(),status=r.status)
        lines=(await r.text()).splitlines()
    names=('vllm:num_preemptions_total','vllm:request_num_preemptions_sum',
           'vllm:request_num_preemptions_count','vllm:request_success_total')
    data={}
    for name in names:
        vals=[float(x.rsplit(' ',1)[-1]) for x in lines if x.startswith(name+'{')]
        if vals:data[name]=sum(vals)
    return dict(ts=time.time(),values=data)


def windows(custom):
    for r in range(1,REPS+1):
        for scene in SCENES if r%2 else SCENES[::-1]:
            arms=ARMS if custom else ('native',)
            if r%2==0:arms=arms[::-1]
            if r>2:arms=arms[2:]+arms[:2]
            for arm in arms:
                yield f'r{r}-{arm}-{scene}',arm,scene


async def replay(url,sub,custom):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=150),
            connector=aiohttp.TCPConnector(limit=24,keepalive_timeout=60)) as s:
        async def launch(label,arm,jobs):
            if custom:
                save(sub/'control.tmp',dict(arm=arm,label=label))
                (sub/'control.tmp').replace(sub/'control.json')
            async def prime():
                async with s.get(url+'/health') as r:
                    assert r.status==200
                    await r.read()
            await asyncio.gather(*(prime() for _ in jobs))
            before=await counters(s,url)
            t0=time.perf_counter()+.09
            rows=await asyncio.gather(*(send(TaggedSession(s,label,q['id']),url,q,t0) for q in jobs))
            origin=time.time()-(time.perf_counter()-t0)
            finish=time.time()
            await asyncio.sleep(.13)
            after=await counters(s,url)
            save(sub/(label+'.json'),dict(origin=origin,end=finish,rows=rows,before=before,after=after))
            print(label,'duration',round(finish-origin,3),'max_lag_ms',round(max(x['lag'] for x in rows),2),
                  'counts',after.get('values',{}).get('vllm:num_preemptions_total'),finish,flush=True)
        for name in ('light','pair','growth'):
            await launch('warm-'+name,'observe' if custom else 'native',
                         [dict(q,max_tokens=16) for q in INPUTS[name]])
        for label,arm,scene in windows(custom):
            await launch(label,arm,INPUTS[scene])


def start(out,server):
    custom=server=='custom'
    assert server in ('native','custom')
    model=Path(os.environ['MODELS']).resolve()/'Qwen3-4B'
    sub=out/server
    sub.mkdir()
    port=free_port()
    cmd=vllm_args(model,port,2048,1536,16,False)
    cmd.remove('--enforce-eager')
    cmd[cmd.index('--gpu-memory-utilization')+1]=os.getenv('GPU_FRAC','0.84')
    cmd+=['--seed','42','--async-scheduling','--block-size',str(PAGE),
          '--num-gpu-blocks-override',str(BLOCKS)]
    if custom:
        cmd+=['--scheduler-cls','kv_scheduler.KVPressure']
        os.environ['KV_CONTROL']=str(sub/'control.json')
        save(sub/'control.json',dict(arm='observe',label='init'))
        cmd=['env','PYTHONPATH='+os.environ['PYTHONPATH']]+cmd
    save(sub/'config.json',dict(**metadata(model),ts=time.time(),cmd=cmd,server=server,
                                 affinity=sorted(os.sched_getaffinity(0)),windows=list(windows(custom))))
    print('start',server,time.time(),flush=True)
    with service(cmd,port,sub/'server.log',timeout=900) as url:
        print('ready',server,time.time(),flush=True)
        asyncio.run(replay(url,sub,custom))
    save(sub/'done.json',dict(ts=time.time()))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    if version('vllm').split('+')[0]!='0.32.0':
        raise RuntimeError('requires vLLM 0.32.0')
    pkg=distribution('vllm')
    scripts=['config/scheduler.py','v1/core/sched/scheduler.py','v1/core/kv_cache_manager.py',
             'v1/core/sched/async_scheduler.py','v1/core/sched/request_queue.py']
    hashes={s:hashlib.sha256(pkg.locate_file('vllm/'+s).read_bytes()).hexdigest() for s in scripts}
    out=Path(sys.argv[1]).resolve()
    cfg=dict(reps=REPS,scenes=INPUTS,arms=list(ARMS),blocks=BLOCKS,block_size=PAGE,
             gpu=os.environ['CUDA_VISIBLE_DEVICES'],models=os.environ['MODELS'],
             gpu_frac=os.getenv('GPU_FRAC','0.84'),vllm_sha256=hashes)
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_bytes())!=cfg:
        raise RuntimeError('refusing to mix incompatible runs')
    save(out/'plan.json',cfg)
    for server in sys.argv[2:] or ['native','custom']:
        start(out,server)
