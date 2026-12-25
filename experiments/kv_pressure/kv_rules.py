"""Single-group Qwen3, contiguous logical positions, automatic prefix cache off."""
from pathlib import Path
import json

PAGE=16
BLOCKS=128
RESERVE=32
VIEW=96
SCENES=('light','pair','headroom','growth','queue')
ARMS=('observe','watermark','admit','cost','both')
REPS=4


def cases():
    frozen=json.loads((Path(__file__).resolve().parents[1]/'spec_pressure'/'cases.json').read_bytes())
    light=frozen['mix4']
    material=frozen['insert4'][-1]['token_ids']
    def create(lengths,outputs,arrivals):
        jobs=[]
        for i,(length,n,ms) in enumerate(zip(lengths,outputs,arrivals,strict=True)):
            suffix=frozen['mix8'][i]['token_ids']
            assert len(suffix)<=length<=len(material)
            ids=material[:length-len(suffix)]+suffix
            jobs.append(dict(id=i,token_ids=ids,ms=ms,max_tokens=n))
        return jobs
    growth=[256,400,464,656]
    offsets=[0,22,44,66]
    return {
        'light': light,
        'pair':create([944,976],[16,16],[0,22]),
        'headroom':create([208,416,560,736],[160]*4,offsets),
        'growth':create(growth,[160]*4,offsets),
        'queue':create(growth+[96,112],[160]*4+[64,64],offsets+[520,900]),
    }


def pages(n):
    return (n+PAGE-1)//PAGE


def snapshot(request,held):
    # num_tokens counts committed input + output. In-flight placeholders are
    # known as well, and bounded here by the requested generation budget.
    prompt=request.num_prompt_tokens
    ceiling=prompt+request.max_tokens
    now=min(ceiling,max(request.num_computed_tokens,request.num_tokens+request.num_output_placeholders))
    return dict(id=request.request_id,held=held,now=now,seen=request.num_computed_tokens,
                remaining=ceiling-now,preemptions=request.num_preemptions)


def future_blocks(row,horizon):
    return max(row['held'],pages(row['now']+min(horizon,row['remaining'])))


def allowed(running,waiting,capacity,limit):
    """Largest fitting FIFO prefix. A single fitting request always advances."""
    budget=sum(future_blocks(x,RESERVE) for x in running)
    count=len(running)
    stop=None
    for item in waiting:
        if count>=limit:
            break
        needed=future_blocks(item,RESERVE)
        if count and budget+needed>capacity:
            stop=dict(id=item['id'],projected=budget+needed,capacity=capacity)
            break
        if not count and pages(item['now'])>capacity:
            raise ValueError('request cannot fit even in an empty pool')
        budget+=needed
        count+=1
    return count,stop


def victim_order(running,capacity):
    """Primary protection for repeat victims and nearly completed requests.

    Among other rows, prefer one whose removal gives enough runway for a
    bounded decode horizon, then minimize already computed logical tokens.
    FIFO rank only breaks ties: newer rows yield first.
    """
    need=max(0,sum(future_blocks(r,VIEW) for r in running)-capacity)
    ranked=[]
    for i,r in enumerate(running):
        relief=future_blocks(r,VIEW)
        key=(r['preemptions'],int(r['remaining']<=PAGE),max(0,need-relief),r['seen'],-i)
        ranked.append((key,r['id']))
    return [rid for _,rid in sorted(ranked)],need


def duplicate(high,start,n):
    """Physical work repeated at a logical position, including old decodes."""
    if start>high:
        raise ValueError('unaccounted position jump without APC')
    return max(0,min(high,start+n)-start),max(high,start+n)
