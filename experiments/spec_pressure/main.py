"""Real loopback SSE. Same workload, serving flags and warm-up for both baseline and custom servers."""
from pathlib import Path
import os,signal,json,sys,asyncio,time
import aiohttp
import traffic
from runtime import service,save,free_port,metadata,vllm_args
from bench import spec
from workload import send
from decision import ARMS

def stop(*args):
    raise KeyboardInterrupt

def long_plan(arms):
    jobs=[(r,a) for r in (1,2) for a in (arms if r==1 else list(reversed(arms)))]
    return jobs

async def replay(url,sub,arms):
    import moon
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=360),
             connector=aiohttp.TCPConnector(limit=72,keepalive_timeout=120)) as s:
        for name in ('qa1','mix4','insert4','mix12'):
            t=time.perf_counter()+.09
            rows=await asyncio.gather(*(send(s,url,dict(q,max_tokens=24),t) for q in traffic.cases[name]))
            save(sub/('warm-'+name+'.json'),dict(origin=time.time()-(time.perf_counter()-t),rows=rows))
        for i,arm in long_plan(arms):
            label=f'r{i}-{arm}-{moon.dataset}'
            traffic.activate(sub,arm,label)
            async def health():
                async with s.get(url+'/health') as resp:
                    assert resp.status==200
                    await resp.read()
            await asyncio.gather(*(health() for _ in moon.jobs))
            print('launch',label,time.time(),flush=True)
            t=time.perf_counter()+.25
            rows=await asyncio.gather(*(moon.one(s,url,q,b,t) for q,b in zip(moon.jobs,moon.payload)))
            save(sub/(label+'.json'),dict(origin=time.time()-(time.perf_counter()-t),rows=rows))
            print('complete',label,time.time(),max(r['lag'] for r in rows),flush=True)
            await asyncio.sleep(.3)

def main(root,arms):
    trace=os.environ['TRACE']
    assert trace in ('short','conversation','toolagent')
    assert arms and set(arms)<=set(ARMS) and len(set(arms))==len(arms)
    sub=root/'0-custom'
    sub.mkdir()
    if trace!='short':
        import moon
        save(root/'workload.json',dict(dataset=trace,inputs=moon.info))
    base=Path(os.environ['MODELS'])
    model=base/'Qwen3-4B'
    port=free_port()
    cmd=vllm_args(model,port,2048,2048 if trace=='short' else 32768,16,False)
    if trace!='short':
        cmd[cmd.index('--gpu-memory-utilization')+1]='0.86'
        cmd+=['--block-size','16','--num-gpu-blocks-override','2560']
    cmd.remove('--enforce-eager')
    cmd+=['--seed','42','--async-scheduling','--speculative-config',json.dumps(spec('dyn',base)),
          '--per-request-spec-decode-metrics','detailed','--scheduler-cls',
          'pressure_scheduler.PressureScheduler','--worker-extension-cls','skip.SkipWorker']
    os.environ.update(SPEC_CONTROL=str(sub/'control.json'),SPEC_SKIP_TRACE=str(sub/'skip.jsonl'))
    save(sub/'control.json',dict(mode='table',label='init'))
    save(sub/'config.json',dict(**metadata(model),ts=time.time(),cmd=cmd,mode='custom',arm='dyn',
         cpu=sorted(os.sched_getaffinity(0)),flashinfer=os.getenv('VLLM_USE_FLASHINFER_SAMPLER'),
         policies=arms,trace=trace))
    print('start',trace,arms,time.time(),flush=True)
    with service(['env','PYTHONPATH='+os.environ['PYTHONPATH']]+cmd,port,sub/'server.log') as url:
        print('ready',trace,time.time(),flush=True)
        if trace=='short':
            asyncio.run(traffic.run(url,sub,'custom',arms))
        else:
            asyncio.run(replay(url,sub,arms))
    save(sub/'done.json',dict(ts=time.time()))
    save(root/'finished.json',dict(ts=time.time()))
    print('done',trace,time.time())

if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    main(Path(sys.argv[1]),sys.argv[2:])
