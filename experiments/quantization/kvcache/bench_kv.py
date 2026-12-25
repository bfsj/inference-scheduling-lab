"""One vLLM process per arm. Run from experiments/quantization."""
import json
import math
import os
from pathlib import Path
import sys
import time
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
os.environ['VLLM_USE_FLASHINFER_SAMPLER']='0'
from workload import BATCHES, KV_TOKENS, SEED, STEPS, grid, inputs, fingerprint

# Each K and V has 128 elements plus one 32-bit field for per-token scales.
FORMATS = {"bf16": ("auto", 256), "int8": ("int8_per_token_head", 132),
           "fp8": ("fp8_per_token_head", 132), "int4": ("int4_per_token_head", 68)}
SHAPES = [(1,512),(4,512),(4,4096),(16,4096)]


def main(model, out, arm):
    import torch
    import vllm
    import triton
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    weight, cache = arm.split('-')
    assert weight in ('bf16', 'fp8', 'gptq')
    dtype, side = FORMATS[cache]
    params = dict(seed=SEED, tensor_parallel_size=1, dtype='bfloat16',
        attention_config={'backend':'TRITON_ATTN'}, kv_cache_dtype=dtype,
        block_size=16, max_num_seqs=32, max_model_len=4224,
        kv_cache_memory_bytes=KV_TOKENS * 36 * 8 * 2 * side,
        long_prefill_token_threshold=0, long_prefill_token_threshold_adaptive=False,
        max_num_batched_tokens=4096, enable_chunked_prefill=True, enable_prefix_caching=False,
        async_scheduling=False, gpu_memory_utilization=.90, generation_config='vllm',
        disable_log_stats=True, skip_tokenizer_init=True, enforce_eager=False,
        compilation_config=dict(mode=0, cudagraph_mode='FULL_DECODE_ONLY',
                        cudagraph_capture_sizes=list(BATCHES), cudagraph_num_of_warmups=1))
    f = (out/'raw.jsonl').open('x')
    def emit(kind, **data):
        print(json.dumps(dict(kind=kind, arm=arm, time=time.time(), **data),
                         separators=(',',':'),allow_nan=False), file=f, flush=True)
    emit('config', args=params, torch=torch.__version__, vllm=vllm.__version__,
         cuda=torch.version.cuda, triton=triton.__version__, gpu=torch.cuda.get_device_name())
    # Probe actual layer implementations and cache storage on a warm-up call.
    original = Qwen3ForCausalLM.compute_logits
    inspected = False
    force = None
    def observe(self, *a, **kw):
        nonlocal inspected
        y = original(self, *a, **kw)
        if not inspected:
            layers, proj = [], []
            for name, layer in self.named_modules():
                if name.endswith('self_attn.attn'):
                    tensor = layer.kv_cache
                    if isinstance(tensor,(list,tuple)): tensor = tensor[0]
                    layers.append(dict(name=name, impl=type(layer.impl).__name__,
                        cache=layer.kv_cache_dtype, shape=list(tensor.shape),
                        tensor_type=str(tensor.dtype), bytes=tensor.numel()*tensor.element_size(),
                        query_quant=type(layer.query_quant).__name__))
                if name.endswith(('qkv_proj','o_proj','gate_up_proj','down_proj')):
                    method = layer.quant_method
                    kernel = getattr(method,'fp8_linear',getattr(method,'kernel',None))
                    proj.append((type(method).__name__,type(kernel).__name__))
            emit('layers', layers=layers, proj=proj)
            print('PATH',layers[:1],len(layers),Counter(proj),flush=True)
            inspected = True
        if force is not None:
            # Read the original logits BEFORE imposing the known next token.
            targets, losses = force
            t = targets[:,len(losses),None]
            assert len(y) == len(t)
            losses.append(-y.float().log_softmax(-1).gather(1,t).flatten())
            y.fill_(-float('inf')).scatter_(1,t,0.)
        return y
    Qwen3ForCausalLM.compute_logits = observe
    llm = LLM(model=str(model.resolve()), **params)
    engine = llm.llm_engine
    serial = 0
    def batch(prompts, steps, kind, r):
        nonlocal serial
        serial += 1
        ids = [f'{serial}-{j}' for j in range(len(prompts))]
        param = SamplingParams(temperature=0, ignore_eos=True, max_tokens=steps,
            detokenize=False, output_kind=RequestOutputKind.DELTA)
        result, times = {k:[] for k in ids}, {k:[] for k in ids}
        assert not engine.has_unfinished_requests()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        wall = time.time()
        start = time.perf_counter_ns()
        for rid, prompt in zip(ids,prompts):
            engine.add_request(rid,dict(prompt_token_ids=prompt),param)
        count = 0
        while engine.has_unfinished_requests():
            pieces = engine.step()
            now = time.perf_counter_ns()-start
            count += 1
            assert count < 2048
            for piece in pieces:
                new = piece.outputs[0].token_ids
                if new:
                    assert len(new)==1
                    times[piece.request_id].append(now)
                    result[piece.request_id].extend(new)
        torch.cuda.synchronize()
        elapsed = time.perf_counter_ns()-start
        seq = [result[k] for k in ids]
        assert all(len(x)==steps for x in seq)
        if kind != 'teacher':
            emit(kind, r=r,b=len(ids),n=len(prompts[0]), inp=fingerprint(prompts),
                start=wall,end=time.time(), ns=elapsed, events_ns=[times[k] for k in ids],
                ids=seq, engine_steps=count,peak_alloc=torch.cuda.max_memory_allocated())
            print(kind,r,len(ids),len(prompts[0]),round(steps*len(ids)*1e9/elapsed,2),flush=True)
        return seq

    batch(inputs(4,128,0),8,'warm',0)
    assert inspected
    samples = json.loads(Path('gptq/data/test.ids.json').read_text())
    assert len(samples)==32 and all(len(s)==256 for s in samples)
    # Match the prior WikiText prompt-logprob test, then replay using real decode.
    p = SamplingParams(temperature=0, ignore_eos=True, max_tokens=1,
                       detokenize=False,prompt_logprobs=1)
    for i, seq in enumerate(samples):
        engine.add_request('text-'+str(i), dict(prompt_token_ids=seq), p)
        (record,) = engine.step()
        assert record.finished and record.prompt_token_ids==seq
        rows = record.prompt_logprobs
        assert len(rows)==256 and rows[0] is None
        vals = [-float(x[t].logprob) for x,t in zip(rows[1:],seq[1:])]
        emit('prompt', i=i, prompt=fingerprint(seq), nll=vals)
    print('PROMPT_DONE',flush=True)
    targets = [x[1:] for x in samples]
    force = torch.tensor(targets,device='cuda',dtype=torch.long), []
    got = batch([s[:1] for s in samples],255,'teacher',0)
    assert got == targets, 'teacher forcing row order changed'
    nll = torch.stack(force[1],dim=1).tolist()
    force = None
    for i, row in enumerate(nll):
        assert len(row)==255
        emit('teacher', i=i, prompt=fingerprint(samples[i]), nll=row, tokens_checked=len(got[i]))
    print('TEACHER_DONE',math.exp(sum(map(sum,nll))/8160),flush=True)
    for b in BATCHES:
        batch(inputs(b,128,0),8,'warm',0)
    for b,n in SHAPES:
        batch(inputs(b,n,0),8,'prime',0)
    emit('memory', allocated=torch.cuda.memory_allocated())
    for r in (1,2,3):
        for b,n in grid(r):
            if (b,n) in SHAPES:
                batch(inputs(b,n,r),STEPS,'grid',r)
    emit('done')
    print('OK',arm,flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
