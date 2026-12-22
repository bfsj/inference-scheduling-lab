"""Sanity checks without importing the GPU engine or creating GPU contexts."""
from pathlib import Path
import argparse, os, hashlib, json, sys
from importlib.metadata import distribution, version
from itertools import permutations
from collections import Counter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'repo/native'))
from capacity_rules import MODES,RATES,grade,frontier,extension
from slo_bench import sequence
from workloads import prepare,digest
SOURCE={"scheduler.py":"d9a39870286c424cef2fc0730e24092ee3df67e848608e2278944846bab804ae",
        "async_scheduler.py":"38d296e77e4d612e696241c67298eb1ca9b6a48b483cd33d35495bf31691032e"}
TRACE="7abd92a352f41c803259842f7c71f45d4eab34192980d4d6a2a7893c50bda7e9"
def checks(model=None):
    if not __debug__:raise ValueError("run without -O")
    runs=list(sequence(list(MODES),list(RATES),4,0))
    assert len(runs)==112==len(set(r['case'] for r in runs))
    for rate in RATES:
        x=[r['mode'] for r in runs if r['rate']==rate]
        assert all(set(x[i::4])==set(MODES) for i in range(4))
        assert sorted((x[i],x[i+1]) for i in range(16) if i%4!=3)==sorted(permutations(MODES,2))
    assert grade([61]*4)=="pass" and grade([60]+[64]*3)=="fail" and grade([None]+[64]*3)=="unknown"
    assert frontier({8:"pass",12:"fail",16:"pass"})==dict(highest=8,next=12,status="fail")
    assert frontier({8:"unknown",12:"pass"})["highest"] is None
    assert frontier({8:"pass",10:"pass",12:"pass"})["status"]=="open"
    assert extension({"one":{"8":[61]*4,"12":[60]+[64]*3}})
    assert not extension({"one":{"8":[61]*4,"12":[60,None]+[64]*2}})
    hold=prepare('holdout')
    assert digest(hold)==TRACE
    assert len(hold["requests"])==64 and len(hold["warmup"])==4
    assert sum(len(q["token_ids"]) for q in hold["requests"])==24031
    assert Counter(q["max_tokens"] for q in hold["requests"])=={8:48,128:16}
    assert max(len(q["token_ids"])+q["max_tokens"] for q in hold["requests"])<=1024
    print("order, transition, scoring boundaries and frozen prompts OK")
    if model:
        from tokenizers import Tokenizer
        import aiohttp,psutil,pynvml
        assert os.access(Path(sys.executable).with_name("vllm"),os.X_OK)
        versions={k:version(k) for k in ("torch","vllm","transformers","aiohttp","psutil","nvidia-ml-py","tokenizers")}
        assert versions["vllm"]=="0.32.0"
        print(json.dumps(versions,sort_keys=True))
        folder=distribution("vllm").locate_file("vllm/v1/core/sched")
        actual={n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in SOURCE}
        assert actual==SOURCE,actual
        print(json.dumps(actual,sort_keys=True))
        tok=Tokenizer.from_file(str(model/"tokenizer.json"))
        text=json.loads((ROOT/"tickets.json").read_bytes())
        for stage in ("warmup","requests"):
            for r,q in zip(text[stage],hold[stage],strict=True):
                assert tok.encode(r["raw"],add_special_tokens=False).ids==q["token_ids"]
        print("tokenizer confirmed all 68 independent texts")
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",type=Path)
    checks(ap.parse_args().model)

