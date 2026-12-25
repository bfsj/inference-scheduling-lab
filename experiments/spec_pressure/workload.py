"""SSE token timestamps and vLLM per-request counters. No tensor hooks."""
import asyncio,json,time
from runtime import parse_event

async def send(session,url,q,t0):
    await asyncio.sleep(max(0,t0+q['ms']/1000-time.perf_counter()))
    body=dict(model='bench',prompt=q['token_ids'],max_tokens=q['max_tokens'],temperature=0,
              ignore_eos=True,stream=True,return_token_ids=True,stream_options={'include_usage':True})
    t=time.perf_counter()
    stamp=time.time()
    events=[];usage=None;metrics=None;done=False
    async with session.post(url+'/v1/completions',json=body) as r:
        if r.status!=200: raise RuntimeError((r.status,(await r.text())[:1000]))
        async for raw in r.content:
            dt=(time.perf_counter()-t)*1000
            if not raw.startswith(b'data:'):continue
            s=raw[5:].strip().decode()
            ids=parse_event(s)
            if ids is None:done=True;break
            if ids:events.append([dt,ids])
            data=json.loads(s)
            usage=data.get('usage') or usage
            metrics=data.get('metrics') or metrics
    assert done and usage and usage['prompt_tokens']==len(q['token_ids'])
    assert sum(len(i) for _,i in events)==usage['completion_tokens']==q['max_tokens']
    return dict(id=q['id'],start=stamp,end=time.time(),lag=(t-t0)*1000-q['ms'],
                e2e=(time.perf_counter()-t)*1000,usage=usage,events=events,metrics=metrics)
