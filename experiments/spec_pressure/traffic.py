"""Repeat each workload four times, rotating order. Always drain before changing policy."""
import asyncio,json,time,random
from pathlib import Path
import aiohttp
from runtime import save
from workload import send


HERE=Path(__file__).resolve().parent
cases=json.loads((HERE/'cases.json').read_bytes())
def activate(sub,mode,label):
    if (sub/'control.json').exists():
        save(sub/'next.tmp',dict(mode=mode,label=label))
        (sub/'next.tmp').replace(sub/'control.json')

async def run(url,sub,mode,arms=None):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60),
                    connector=aiohttp.TCPConnector(limit=64,force_close=True)) as s:
        async def one(label,policy,qs):
            activate(sub,policy,label)
            t=time.perf_counter()+.045
            rows=await asyncio.gather(*(send(s,url,q,t) for q in qs))
            save(sub/(label+'.json'),dict(origin=time.time()-(time.perf_counter()-t),rows=rows))
            print(mode,label,round(max(q['ms']+r['lag']+r['e2e'] for r,q in zip(rows,qs)),2),
                  round(max(r['lag'] for r in rows),2),time.time(),flush=True)
            await asyncio.sleep(.055)
        names=list(cases)
        for name in ('qa1','mix4','mix8','mix12','copy1','insert4','tail12'):
            await one('warm-'+name,'table',[dict(q,max_tokens=min(q['max_tokens'],40)) for q in cases[name]])
        for n in range(1,5):
            order=names.copy()
            random.Random(72500+n).shuffle(order)
            for name in order:
                group=arms if mode=='custom' else [mode]
                j=(n-1)%len(group)
                for a in group[j:]+group[:j]:
                    await one(f'r{n}-{a}-{name}',a,cases[name])
        if mode=='k2':
            (sub/'graph.on').touch()
            await asyncio.sleep(.65)
            await one('probe-replay',mode,cases['mix4'])
