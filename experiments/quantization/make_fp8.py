"""Offline conversion of the original Qwen3-4B, no GPU and no network."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

B=128


def quantize(w):
    n,k=w.shape
    assert n%B==k%B==0
    x=w.float().view(n//B,B,k//B,B)
    amax=x.abs().amax((1,3)).clamp_min(1e-12)
    scale=amax / torch.finfo(torch.float8_e4m3fn).max
    s=scale[:,None,:,None]
    q=(x/s).clamp(-448,448).to(torch.float8_e4m3fn)
    err=(q.float()*s-x).square().sum().item()
    energy=x.square().sum().item()
    assert err>=0 and err<0.01*energy
    return q.view(n,k),scale,err,energy


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('dest',type=Path)
    a=ap.parse_args()
    src,dst=a.source,a.dest
    dst.mkdir(exist_ok=False)
    t=time.monotonic()
    cfg=json.loads((src/'config.json').read_text())
    assert cfg['model_type']=='qwen3' and cfg['num_hidden_layers']==36 and cfg['tie_word_embeddings']
    cfg['quantization_config']=dict(activation_scheme='dynamic',fmt='e4m3',quant_method='fp8',
                                    weight_block_size=[B,B])
    for f in ('tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','generation_config.json','LICENSE'):
        shutil.copyfile(src/f,dst/f)
    idx='model.safetensors.index.json'
    weight_map=json.loads((src/idx).read_text())['weight_map']
    result={}
    records={}
    sizes=[0,0]
    shards={}
    for file in sorted(set(weight_map.values())):
        output={}
        shards[file]=dict(bf16=digest(src/file))
        with safe_open(src/file,framework='pt',device='cpu') as f:
            for key in f.keys():
                assert weight_map[key]==file
                w=f.get_tensor(key)
                sizes[0]+=w.nbytes
                if key.endswith('_proj.weight'):
                    assert w.dtype==torch.bfloat16
                    q,s,e,d=quantize(w)
                    output[key]=q
                    output[key+'_scale_inv']=s
                    records[key]=dict(shape=list(w.shape),err2=e,energy=d)
                else:
                    output[key]=w
        result.update(dict.fromkeys(output,file))
        sizes[1]+=sum(v.nbytes for v in output.values())
        save_file(output,dst/file,metadata={'format':'pt'})
        shards[file]['fp8']=digest(dst/file)
        print('saved',file,len(records),flush=True)
        del output
    assert len(records)==252 and len(result)==len(weight_map)+252
    (dst/idx).write_text(json.dumps(dict(metadata=dict(total_size=sizes[1]),weight_map=result),indent=2))
    (dst/'config.json').write_text(json.dumps(cfg,indent=2))
    metrics=dict(tensor_bytes=sizes,seconds=time.monotonic()-t,torch=torch.__version__,weights=records,shards=shards,
                 relative_l2=(sum(t['err2'] for t in records.values())/sum(t['energy'] for t in records.values()))**.5)
    (dst/'conversion.json').write_text(json.dumps(metrics,indent=2))
    print('bytes',sizes,'relative_l2',metrics['relative_l2'],'seconds',metrics['seconds'])


if __name__=='__main__':
    main()
