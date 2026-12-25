"""Convert Qwen3-4B to W4 and score weights on an independent fixed-history split."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from importlib.metadata import version

import torch

from model import quantize, evaluate, qwen_config, clock
from data import load, ngrams, fingerprint

PINNED={
    'train':'57342b9d1c7283662b023c5c8f0c8c498e934f110836fa20082ca8752d4c93a2',
    'test':'2067bb6e003a6e2f350083f609252563d90fa7e90f483f10034440adc95b22a8',
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def weights(directory):
    return {f.name:dict(sha256=digest(f),bytes=f.stat().st_size)
            for f in sorted(directory.glob("*.safetensors"))}


def write(folder,name,data):
    with (folder/name).open('x',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(data,sort_keys=True,allow_nan=False)+'\n')


def main():
    if not __debug__:
        raise ValueError("Run without -O")
    ap=argparse.ArgumentParser()
    ap.add_argument("model",type=Path)
    ap.add_argument("data",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--fp8",type=Path,required=True,help="Dequantize the sibling FP8 weights for a separate W8A16 score")
    args=ap.parse_args()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    if (out/"plan.json").exists() or any((out/name).exists() for name in ("rtn","gptq")):
        raise ValueError("Use a new output directory")
    cfg=qwen_config(args.model)
    assert (cfg.num_hidden_layers,cfg.hidden_size,cfg.intermediate_size,cfg.tie_word_embeddings)==(36,2560,9728,True)
    assert torch.cuda.device_count()==1
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(721)
    device=torch.device("cuda:0")
    meta=json.loads((args.data/"data.json").read_bytes())
    assert all(meta[part]['ids_sha256']==v for part,v in PINNED.items())
    train=load(args.data,'train')
    assert fingerprint(train)==PINNED['train']
    paths=dict(bf16=args.model,fp8=args.fp8,rtn=out/"rtn",gptq=out/"gptq")
    plan=dict(model="Qwen3-4B",seed=721,device=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
              versions={p:version(p) for p in ("transformers","tokenizers","torch","safetensors")},
              scripts={p.name:digest(p) for p in (Path(__file__).parent/f for f in
                       ("data.py","solver.py","model.py","quantize.py"))},data=meta,
              activation="bfloat16",attention="sdpa",matmul=torch.get_float32_matmul_precision(),
              damping=.01,group_size=128,bits=4,desc_act=False,symmetric=True)
    write(out,"plan.json",plan)
    origin={name:weights(paths[name]) for name in ("bf16","fp8")}
    assert len(origin['bf16'])==len(origin['fp8'])==3
    fp8=json.loads((paths["fp8"]/"conversion.json").read_bytes())
    assert all(fp8["shards"][k][m]==info["sha256"] for m,files in origin.items() for k,info in files.items())
    torch.cuda.reset_peak_memory_stats()
    summary=quantize(args.model,out,cfg,torch.tensor(train,device=device),device)
    summary['peak_bytes']=torch.cuda.max_memory_allocated()
    write(out,"conversion.json",summary)
    origin.update({name:weights(paths[name]) for name in ("rtn","gptq")})
    write(out,"checkpoints.json",origin)
    print("CHECKPOINTS_READY",time.time(),flush=True)
    test=load(args.data,'test')
    assert fingerprint(test)==PINNED['test']
    assert not set.union(*(ngrams(x) for x in train)) & set.union(*(ngrams(x) for x in test))
    t0=clock(device)
    torch.cuda.reset_peak_memory_stats()
    audit=evaluate(paths,cfg,torch.tensor(test,device=device),device)
    audit.update(seconds=clock(device)-t0,peak_bytes=torch.cuda.max_memory_allocated())
    write(out,"quality.json",audit)
    print("GPTQ_OK",time.time(),flush=True)


if __name__=="__main__":
    main()
