"""Generate independent synthetic stock ledgers, fixed token counts. CPU only."""
from plan import *
from pathlib import Path
import argparse
import gzip
import random


def sample(t, c, code, seed):
    # Tokenize per line. Reproduce exact token IDs with the archived gzip instead
    # of depending on whitespace normalization or a tokenizer during replay.
    rng = random.Random(seed)
    dep = rng.choice(["机电", "电子", "仪表", "制冷", "通信", "光学", "机械", "设备"])
    prompt = t.encode(f"分仓盘点记录 {code}，部门 {dep}。请检查各批次的库存量并汇总。\n").ids
    last = t.encode("\n根据上表，按批次号列出数量最多的五项物料，并写出核算方法。\n").ids
    counter = 0
    while len(prompt) + len(last) < c:
        counter += 1
        unit = rng.choice(["变压器", "电容", "接头", "绕组", "接线板", "连接线", "滤波器", "光纤"])
        prompt += t.encode(f"{counter} 批次{rng.randint(100000,999999)} {unit} 收{rng.randint(10,100)}件 发{rng.randint(0,9)}件\n").ids
    ids = prompt[:c-len(last)] + last
    assert len(ids) == c and min(ids)>=0 and max(ids)<151643
    return ids


def main(model,dest):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    data = {}
    unique = set()
    for phase,i,k,_ in schedule():
        rows=[]
        name=key(k,i)
        for j,c in enumerate(CONTEXTS[k]):
            code=f"mixed/{name}/{j}"
            row=sample(tokenizer,c,code,fingerprint([SEED,code]))
            digest=fingerprint(row)
            assert digest not in unique
            unique.add(digest)
            rows.append(row)
        data[name]=rows
    assert len(unique)==108
    with dest.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0))
    print(len(data),len(unique),fingerprint(data),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    a=p.parse_args()
    main(a.model,a.dest)
