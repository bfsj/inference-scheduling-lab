"""Paired fixed-arrival Mooncake HTTP trials. Raw timestamps and budgets, proxy text."""
import asyncio,os,time,json
from runtime import parse_event
from moon_input import materialize
dataset=os.environ['TRACE']
jobs,info=materialize(dataset)

def content(q):
    body=dict(model='bench',prompt=q['token_ids'],max_tokens=q['max_tokens'],temperature=0,ignore_eos=True,
              stream=True,return_token_ids=True,stream_options={'include_usage':True})
    return json.dumps(body,separators=(',',':')).encode()
payload=[content(q) for q in jobs]

async def one(s,url,q,b,t0):
    await asyncio.sleep(max(0,t0+q['ms']/1000-time.perf_counter()))
    stamp=time.time()
    t=time.perf_counter();events=[];usage=metrics=None;done=False
    async with s.post(url+'/v1/completions',data=b,headers={'Content-Type':'application/json'}) as r:
        if r.status!=200:raise RuntimeError((q['id'],r.status,(await r.text())[:600]))
        async for raw in r.content:
            dt=(time.perf_counter()-t)*1000
            if not raw.startswith(b'data:'):continue
            line=raw[5:].strip().decode()
            ids=parse_event(line)
            if ids is None:done=True;break
            if ids:events.append([dt,ids])
            item=json.loads(line)
            usage=item.get('usage') or usage
            metrics=item.get('metrics') or metrics
    assert done and usage['prompt_tokens']==len(q['token_ids'])
    assert usage['completion_tokens']==q['max_tokens']==sum(len(ts) for _,ts in events)
    print('end',q['id'],usage['completion_tokens'],round(time.perf_counter()-t0,3),flush=True)
    return dict(id=q['id'],start=stamp,end=time.time(),lag=(t-t0)*1000-q['ms'],
                e2e=(time.perf_counter()-t)*1000,usage=usage,events=events,metrics=metrics)
