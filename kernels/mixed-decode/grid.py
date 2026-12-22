"""Four independent variable-length rows, single-step prefill, paired decode graphs."""
import argparse
import gzip
import os
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns, time
from unittest.mock import patch

from plan import *


@contextmanager
def variants(state, context):
    import torch
    from dot4 import GQA
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    capture = CudaGraphManager.capture
    full = ModelCudaGraphManager.run_fullgraph
    kernel = GQA(True)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        md = attn_metadata
        b = query.size(0)
        assert md is not None and md.max_query_len == 1 and b in BATCHES
        assert md.causal is True and self.sliding_window == (-1, -1)
        assert md.mm_prefix_query_range_tensor is None and md.rswa_prefix_lens is None
        assert self.vllm_flash_attn_version == 2 and self.alibi_slopes is None
        assert output_scale is output_block_scale is None and not self.logits_soft_cap
        assert abs(self.scale - 128**-.5) < 1e-8
        assert md.max_seq_len == context+128, md.max_seq_len
        if torch.cuda.is_current_stream_capturing():
            state["layers"][b] += 1
            state["views"][b] = (md.seq_lens, md.block_table)
            if state["layers"][b] == 1:
                state["info"][b] = dict(kv_shape=list(kv_cache.shape),
                    kv_stride=list(kv_cache.stride()), q_stride=list(query.stride()),
                    table_shape=list(md.block_table.shape), table_stride=list(md.block_table.stride()),
                    fa_version=self.vllm_flash_attn_version, max_seq_len=md.max_seq_len,
                    dtype=str(query.dtype), splits=(md.max_seq_len+255)//256)
        k, v = kv_cache.transpose(1, 2).split(128, -1)
        return kernel(query, k, v, md.block_table, md.seq_lens, output, md.max_seq_len)

    def build(self,*args,**kwargs):
        if not isinstance(self, ModelCudaGraphManager):
            return capture(self,*args,**kwargs)
        # vLLM's profiling capture uses a temporary KV pool. Never retain it.
        if self._max_full_descs_to_capture is not None:
            return capture(self,*args,**kwargs)
        bank = {}
        pool = self.pool
        original = FlashAttentionImpl.forward
        state.update(layers=dict.fromkeys(BATCHES,0),views={},info={})
        for mode in ARMS:
            self.graphs = {}
            self.pool = torch.cuda.graph_pool_handle()
            with patch.object(FlashAttentionImpl,"forward", original if mode=="stock" else forward):
                capture(self,*args,**kwargs)
            assert sorted(x.num_tokens for x in self.graphs) == list(BATCHES), self.graphs
            bank[mode] = self.graphs
        assert bank["stock"].keys()==bank["dot"].keys()
        self.pool = pool
        self.graphs = bank["stock"]
        self.grid_bank = bank
        assert state["layers"] == dict.fromkeys(BATCHES,36), state["layers"]
        print("Captured",state["layers"],state["info"],flush=True)

    def replay(self, desc):
        if not hasattr(self,"grid_bank"):
            return full(self,desc)
        arm = state["arm"]
        b = desc.num_tokens
        mode = arm
        assert b == state["batch"] and mode in ARMS
        state["replays"][mode] += 1
        self.graphs = self.grid_bank[mode]
        return full(self,desc)

    with patch.object(CudaGraphManager,"capture",build), \
         patch.object(ModelCudaGraphManager,"run_fullgraph",replay):
        yield


def run(model, file, dest, c):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"]="0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"]="0"
    import torch, triton, vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    items=json.loads(gzip.decompress(file.read_bytes()))
    assert len(items)==27
    # All four true lengths fit in one engine step, including 4,096-token outlier.
    settings=dict(seed=SEED,tensor_parallel_size=1,
              dtype="bfloat16", attention_config={"backend":"FLASH_ATTN"},
              block_size=16, max_num_seqs=max(BATCHES), max_model_len=c+128,
              long_prefill_token_threshold=0, long_prefill_token_threshold_adaptive=False,
              max_num_batched_tokens=MAX_TOKENS, enable_chunked_prefill=True,
              enable_prefix_caching=False, async_scheduling=False, gpu_memory_utilization=.84,
              generation_config="vllm", disable_log_stats=True, skip_tokenizer_init=True,
              compilation_config=dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
                                      cudagraph_capture_sizes=list(BATCHES), cudagraph_num_of_warmups=2))
    state=dict(arm="stock",batch=0,replays=dict.fromkeys(ARMS,0))
    with variants(state,c), dest.open("x",encoding="utf8") as out:
        def save(kind,**kwargs):
            print(json.dumps(dict(t=time(),kind=kind,context=c,**kwargs),separators=(',',':')),file=out,flush=True)
        save('startup',settings=settings,device=torch.cuda.get_device_name(),torch=torch.__version__,
             cuda=torch.version.cuda,vllm=vllm.__version__,triton=triton.__version__,
             model=model.name,inputs_sha=fingerprint(items),
             model_sha=os.environ['GRID_MODEL_DIGEST'])
        llm=LLM(model=str(model.resolve()),**settings)
        engine=llm.llm_engine
        save('init',info=state['info'],layers=state["layers"],memory_allocated=torch.cuda.memory_allocated())
        params=SamplingParams(temperature=0,ignore_eos=True,max_tokens=STEPS+1,detokenize=False,
                              output_kind=RequestOutputKind.CUMULATIVE)
        b=4
        for phase,n,shape,order in schedule():
            prompts=items[key(shape,n)]
            expected=CONTEXTS[shape]
            assert tuple(map(len,prompts))==expected and sum(expected)<=MAX_TOKENS
            digest=fingerprint(prompts)
            for arm in order:
                state.update(batch=b,arm=arm,replays=dict.fromkeys(ARMS,0))
                names=[f"{shape}-{n}-{arm}-{k}" for k in range(b)]
                torch.cuda.synchronize()
                pre_start=time()
                pre_begin=perf_counter_ns()
                for req,prompt in zip(names,prompts,strict=True):
                    engine.add_request(req,dict(prompt_token_ids=prompt),params)
                first=engine.step()
                torch.cuda.synchronize()
                first_elapsed=perf_counter_ns()-pre_begin
                first_out={r.request_id:list(r.outputs[0].token_ids) for r in first}
                assert set(first_out)==set(names) and all(len(q)==1 for q in first_out.values())
                actual_lens={r.request_id:len(r.prompt_token_ids) for r in first}
                assert tuple(actual_lens[q] for q in names)==expected
                assert sum(state["replays"].values())==0, state["replays"]
                lens,table=state["views"][b]
                def snapshot(step):
                    now=lens.tolist()
                    assert now==[m+step for m in expected], (step,expected,now)
                    full=table.tolist()
                    pages=[p[:(m+15)//16] for m,p in zip(now,full,strict=True)]
                    flat=[p for row in pages for p in row]
                    assert len(set(flat))==len(flat) and min(flat)>0
                    assert max(flat)<state["info"][b]['kv_shape'][0]
                    return dict(step=step,lengths=now,pages=pages)
                trace=[]
                spans=[]
                warm=phase=="warm"
                torch.cuda.synchronize()
                start=time()
                begin=perf_counter_ns()
                for i in range(1,STEPS+1):
                    last=engine.step()
                    spans.append(perf_counter_ns()-begin)
                    if warm:
                        trace.append(snapshot(i))
                torch.cuda.synchronize()
                elapsed=perf_counter_ns()-begin
                end=time()
                assert not engine.has_unfinished_requests()
                assert state['replays'][arm]==STEPS==sum(state['replays'].values())
                outputs={r.request_id:list(r.outputs[0].token_ids) for r in last}
                tokens=[outputs[req] for req in names]
                assert len(tokens)==4 and all(len(row)==STEPS+1 for row in tokens)
                assert all(first_out[q][0]==outputs[q][0] for q in names)
                tail=snapshot(STEPS)
                rate=b*STEPS*1e9/elapsed
                save('batch',phase=phase,n=n,shape=shape,arm=arm,batch=b,
                     actual_lens=[actual_lens[q] for q in names],first_elapsed=first_elapsed,
                     pre_start=pre_start,pre_steps=1,begin=start,end=end,elapsed=elapsed,
                     spans=spans,tokens_s=rate,inputs=digest,ids=tokens,trace=trace,tail=tail,
                     replays=state['replays'],max_memory=torch.cuda.max_memory_allocated())
                print(shape,phase,n,arm,f"{rate:.2f}",flush=True)
        save("finished")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("weights",type=Path)
    cli.add_argument("context",type=int,choices=(C,))
    cli.add_argument("dest",type=Path)
    cli.add_argument("--inputs",type=Path,default=Path(__file__).with_name("inputs.json.gz"))
    args=cli.parse_args()
    run(args.weights,args.inputs,args.dest,args.context)
