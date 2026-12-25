"""Re-score the same 8,160 target tokens after prepending real WikiText history."""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

from bench_kv import FORMATS, KV_TOKENS, SEED, fingerprint


def windows(model, data=Path("gptq/data")):
    from tokenizers import Tokenizer
    from gptq.data import load, TOKENIZER
    samples = load(data, "test")
    spec = json.loads((data/"data.json").read_bytes())["test"]
    text = gzip.decompress((data/"test.txt.gz").read_bytes())
    assert hashlib.sha256(text).hexdigest() == spec["text_sha256"]
    assert hashlib.sha256((model/"tokenizer.json").read_bytes()).hexdigest() == TOKENIZER
    ids = Tokenizer.from_file(str(model/"tokenizer.json")).encode(
        text.decode("utf8"), add_special_tokens=False).ids
    assert len(ids)==spec['length']
    groups = []
    for i, start in enumerate(spec["starts"]):
        seq = ids[start-3840:start+256]
        assert len(seq)==4096 and seq[-256:]==samples[i]
        if i:
            assert start - spec["starts"][i-1] >= len(seq)
        groups.append(seq)
    return groups


def main(model, out, arm):
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    texts = windows(model)
    dtype, side = FORMATS[arm.split("-")[1]]
    budget = KV_TOKENS * 36 * 8 * 2 * side
    args = dict(seed=SEED, tensor_parallel_size=1, dtype="bfloat16",
        attention_config={"backend":"TRITON_ATTN"}, kv_cache_dtype=dtype,
        block_size=16, max_num_seqs=32, max_model_len=4224,
        kv_cache_memory_bytes=budget, long_prefill_token_threshold=0,
        long_prefill_token_threshold_adaptive=False, max_num_batched_tokens=1024,
        enable_chunked_prefill=True, enable_prefix_caching=False, async_scheduling=False,
        gpu_memory_utilization=.90, generation_config="vllm", disable_log_stats=True,
        skip_tokenizer_init=True, enforce_eager=True)
    stream = (out/"long.jsonl").open("x")
    def emit(kind, **kw):
        print(json.dumps(dict(kind=kind, arm=arm, **kw), allow_nan=False,
                         separators=(",",":")), file=stream, flush=True)
    emit("config", args=args, vllm=vllm.__version__, torch=torch.__version__)
    old = Qwen3ForCausalLM.compute_logits
    ready = False
    def check(self,*a,**kw):
        nonlocal ready
        if ready:
            layers=[]
            for name,m in self.named_modules():
                if name.endswith("self_attn.attn"):
                    x = m.kv_cache
                    if isinstance(x,(list,tuple)): x=x[0]
                    layers.append(dict(name=name, shape=list(x.shape), dtype=str(x.dtype),
                        bytes=x.numel()*x.element_size(), cache=m.kv_cache_dtype,
                        impl=type(m.impl).__name__, q=type(m.query_quant).__name__))
            print("BOUND", len(layers), layers[:1], sum(l['bytes'] for l in layers), flush=True)
            emit("bound", layers=layers)
            ready = False
        return old(self,*a,**kw)
    Qwen3ForCausalLM.compute_logits = check
    llm = LLM(model=str(model.resolve()), **args)
    engine = llm.llm_engine
    ready = True
    p=SamplingParams(temperature=0, ignore_eos=True, max_tokens=1, detokenize=False, prompt_logprobs=1)
    totals = []
    for i,seq in enumerate(texts):
        rid=f'long-{i}'
        engine.add_request(rid, dict(prompt_token_ids=seq),p)
        finished=[]
        steps=0
        while engine.has_unfinished_requests():
            finished.extend(x for x in engine.step() if x.finished)
            steps+=1
            assert steps<=5
        (item,)=finished
        assert item.request_id==rid and item.prompt_token_ids==seq
        rows=item.prompt_logprobs
        assert len(rows)==4096 and rows[0] is None
        losses=[-float(row[t].logprob) for row,t in zip(rows[1:],seq[1:])]
        assert len(losses)==4095 and all(math.isfinite(v) and v>=0 for v in losses)
        emit("long", i=i, full=fingerprint(seq), prompt=fingerprint(seq[-256:]), steps=steps,nll=losses)
        totals.extend(losses[-255:])
    assert not ready and len(totals)==8160
    emit("done")
    print("LONG_OK", arm, math.exp(math.fsum(totals)/8160), flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
