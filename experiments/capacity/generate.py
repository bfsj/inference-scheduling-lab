"""New synthetic support tickets. Public tokenizers only needed here, not for audit."""
from pathlib import Path
import hashlib,json,os,random
from tokenizers import Tokenizer
root=Path(__file__).resolve().parent
source=root/'repo/results/http-long-output/trace.json'
old=json.loads(source.read_bytes())
model=Path(os.environ['MODEL'])/'tokenizer.json'
assert hashlib.sha256(model.read_bytes()).hexdigest()==old['tokenizer_sha256']
tok=Tokenizer.from_file(str(model))
rng=random.Random(218772)
jobs=[
 ('checkout','结算结果不确定','解释下单记录出现重复时应先核查什么。'),
 ('invoice','导出的发票未更新','给出一个用于判别缓存过期或后端延迟的检查。'),
 ('tracking','物流查询间歇失败','比较成功与失败请求的区域和耗时。'),
 ('warehouse','更新后无法查询到商品库存','列出影响范围和接下来需要的证据。'),
 ('profile','页面刷新后昵称回退','哪些观察与副本不同步相符？'),
 ('payment','收银台的状态长时间没有变化','先列事实，再给出避免重复提交的建议。'),
 ('support','工单列表偶尔出现空页','归纳返回空结果时应该收集的诊断字段。'),
 ('delivery','配送时段页面打不开','说明哪些观测可以排除客户端超时。'),
]
rng.shuffle(jobs)
# Each ticket contains complete, distinct log records. No partial token truncation.
def ticket(i,n,output):
    api,subject,question=jobs[i%len(jobs)]
    code=rng.randint(2000,9999)
    header=f"案例 {code}-{i}，{subject}。服务 /{api}，下列为同一用户在不同时间发出的请求。\n"
    end=f"\n{question}只根据以上信息回答，缺失的信息请标出。\n答："
    lines=[]
    t0=rng.randint(1000,6000)
    for j in range(60):
        t0+=rng.randint(1,43)
        region=rng.choice(['sh','bj','hz','sh','gz'])
        state=rng.choice([200,200,200,204,304,409,503,504])
        line=f"{t0}s {region}{rng.randint(1,8)} {rng.choice(['GET','POST','HEAD'])} {state} {rng.randint(20,2800)}ms {rng.randint(0,10000)}B r{rng.randint(1,9)}\n"
        raw=header+''.join(lines)+line+end
        if len(tok.encode(raw,add_special_tokens=False).ids)>n:
            break
        lines.append(line)
    assert lines and len(set(lines))==len(lines)
    raw=header+''.join(lines)+end
    ids=tok.encode(raw,add_special_tokens=False).ids
    assert len(ids)+output<=1024
    return dict(id=i,token_ids=ids,max_tokens=output),dict(id=i,n=n,length=len(ids),output=output,raw=raw)
targets=[rng.randint(131,315) for _ in range(32)]+[rng.randint(320,510) for _ in range(16)]+[rng.randint(540,890) for _ in range(16)]
rng.shuffle(targets)
long=set(rng.sample(range(64),16))
result,desc={},{}
for phase,limits in [('requests',targets),('warmup',[173,273,372,488])]:
    rows,txt=zip(*(ticket(i if phase=='requests' else i+64,n,128 if phase=='requests' and i in long else 8) for i,n in enumerate(limits)))
    result[phase]=rows
    desc[phase]=txt
seen={tuple(x['token_ids']) for phase in result for x in old[phase]}
fresh={tuple(x['token_ids']) for phase in result for x in result[phase]}
assert len(fresh)==68 and not seen&fresh
for name,data in [('holdout.json',result),('tickets.json',desc)]:
    with (root/name).open('x',encoding='utf8') as f:
        print(json.dumps(data,ensure_ascii=False,indent=1),file=f)
lens=[len(x['token_ids']) for x in result['requests']]
print('min, max, >512, total input, output, distinct lengths',min(lens),max(lens),sum(n>512 for n in lens),sum(lens),sum(x['max_tokens'] for x in result['requests']),len(set(lens)))
print('IDs and lengths >512',[(i,n) for i,n in enumerate(lens) if n>512])
print('long outputs',sorted(long))
