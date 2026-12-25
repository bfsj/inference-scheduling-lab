"""Rebuild exact prompt IDs for paired replays. No original prompt text in Mooncake."""
import json,random,hashlib
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
def load(p):return json.loads((HERE/p).read_bytes())
def materialize(name):
    rows=load(name+'.json')
    refs=load('proxy.json')
    corpus=[r['token_ids'][r['start']:] for r in refs]
    tasks=load('cases.json')['mix12']
    use=Counter(tuple(r['hash_ids'][:j+1]) for r in rows for j in range(r['input_length']//512))
    keys={k:i for i,k in enumerate(use)}
    assert len(keys)<5000
    def block(key,index):
        rng=random.Random(hashlib.sha256((name+str(key)).encode()).digest())
        ids=[151644,872,198] if index==0 else []
        ids.append(20000+keys[key] if key in keys else 28000+key[-1])
        while len(ids)<512:ids+=rng.choice(corpus)+[198]
        return ids[:512]
    plans=[];audit=[]
    for r in rows:
        x,n,i=r['input_length'],r['output_length'],r['id']
        info=dict(id=i,ms=r['timestamp'],input=x,out=n,eligible=x+n<=32768)
        audit.append(info)
        if not info['eligible']:continue
        full,part=divmod(x,512);ids=[]
        for j in range(full):
            k=tuple(r['hash_ids'][:j+1])
            ids+=block(k,j)
        ids+=block((-1,i),full)[:part]
        task=(i-1)%len(tasks)
        suffix=tasks[task]['token_ids'][3:]
        if len(suffix)>=part and use[k]>1:
            # Common last full block must stay identical. Use the short question from ref-01.
            suffix=refs[0]['token_ids'][3:refs[0]['start']]
            task=-1
        assert len(suffix)<part or use[k]==1
        ids[-len(suffix):]=suffix
        assert len(ids)==x
        info.update(task=task,digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        plans.append(dict(id=i,ms=r['timestamp'],max_tokens=n,token_ids=ids))
    for j,r in enumerate(plans):
        for s in plans[:j]:
            expected=0
            for a,b in zip(rows[r['id']-1]['hash_ids'],rows[s['id']-1]['hash_ids']):
                if a!=b:break
                expected+=1
            a,b=r['token_ids'],s['token_ids']
            want=min(len(a)//512,len(b)//512,expected)
            assert a[:want*512]==b[:want*512]
            assert a[:want*512+16]!=b[:want*512+16],(r['id'],s['id'],want)
    return plans,audit

if __name__=='__main__':
    for name in ('conversation','toolagent'):
        plans,audit=materialize(name)
        print(name,len(plans),sum(len(r['token_ids']) for r in plans),sum(r['max_tokens'] for r in plans))
