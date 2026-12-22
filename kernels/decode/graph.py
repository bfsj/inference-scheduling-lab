"""vLLM 0.32.0 V2 runner. Capture three B=4 decode graphs in one engine."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
# Avoid building the optional stochastic sampler during V2 warmup. Measured
# steps always use greedy sampling, identically for the three backends.
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
import torch
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
from dot4 import GQA

MODES = ('stock', 'dot', 'broadcast')


@contextmanager
def variants(state):
    capture = CudaGraphManager.capture
    full = ModelCudaGraphManager.run_fullgraph
    kernels = {'dot': GQA(True), 'broadcast': GQA(False)}

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale=None, output_block_scale=None):
        md = attn_metadata
        assert md is not None and md.max_query_len == 1 and query.size(0) == 4
        assert md.causal is True and self.sliding_window == (-1, -1)
        assert md.mm_prefix_query_range_tensor is None and md.rswa_prefix_lens is None
        assert self.vllm_flash_attn_version == 2 and self.alibi_slopes is None
        assert output_scale is output_block_scale is None and not self.logits_soft_cap
        assert abs(self.scale - 128**-.5) < 1e-8
        name = state["capture"]
        if torch.cuda.is_current_stream_capturing():
            state["layers"][name] += 1
        k, v = kv_cache.transpose(1, 2).split(128, -1)
        return kernels[name](query, k, v, md.block_table, md.seq_lens, output, 1152)

    def build(self, *args, **kwargs):
        if not isinstance(self, ModelCudaGraphManager):
            return capture(self, *args, **kwargs)
        bank = {}
        original_pool = self.pool
        original = FlashAttentionImpl.forward
        state["layers"] = dict(dot=0, broadcast=0)
        for name in MODES:
            # Keep vLLM's input buffers and output destination. Never reuse
            # temporary storage between graphs that may replay out of order.
            self.graphs = {}
            self.pool = torch.cuda.graph_pool_handle()
            state["capture"] = name
            with patch.object(FlashAttentionImpl, 'forward', original if name == 'stock' else forward):
                capture(self, *args, **kwargs)
            assert len(self.graphs) == 1, list(self.graphs)
            bank[name] = self.graphs
        self.pool = original_pool
        self.graphs = bank["stock"]
        self.lab_bank = bank
        assert state["layers"] == dict(dot=36, broadcast=36), state['layers']
        print("captured", state["layers"], flush=True)

    def replay(self, desc):
        mode = state["mode"]
        self.graphs = self.lab_bank[mode]
        assert desc.num_tokens == 4
        state["replays"] += 1
        return full(self, desc)

    with patch.object(CudaGraphManager, "capture", build), \
         patch.object(ModelCudaGraphManager, "run_fullgraph", replay):
        yield


def run(model, inputs, dest):
    prompts = [dict(prompt_token_ids=r['input_ids']) for r in json.loads(inputs.read_bytes())]
    assert [len(p['prompt_token_ids']) for p in prompts] == [1024, 987, 950, 913]
    state = dict(mode='stock', replays=0)
    with variants(state), dest.open('x') as out:
        llm = LLM(model=str(model.resolve()), seed=107, tensor_parallel_size=1,
                  dtype="bfloat16", attention_config={"backend":"FLASH_ATTN"},
                  block_size=16, max_num_seqs=4, max_model_len=1152, max_num_batched_tokens=4096,
                  enable_prefix_caching=False, async_scheduling=False, gpu_memory_utilization=.72,
                  generation_config="vllm", disable_log_stats=True, skip_tokenizer_init=True,
                  compilation_config=dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
                                          cudagraph_capture_sizes=[4], cudagraph_num_of_warmups=2))
        engine = llm.llm_engine
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=65, detokenize=False,
                                output_kind=RequestOutputKind.CUMULATIVE)
        for i in range(7):
            j = (i-1)//2 if i else 0
            choices = MODES[j:] + MODES[:j]
            for active in (choices if i % 2 else choices[::-1]):
                state.update(mode=active, replays=0)
                ids = [f'{i}-{active}-{j}' for j in range(4)]
                for req, prompt in zip(ids, prompts):
                    engine.add_request(req, prompt, params)
                first = engine.step()
                assert len(first) == 4 and all(len(r.outputs[0].token_ids) == 1 for r in first)
                assert state["replays"] == 0
                torch.cuda.synchronize()
                start = time.time()
                begin = time.perf_counter_ns()
                spans = []
                for _ in range(64):
                    last = engine.step()
                    spans.append(time.perf_counter_ns()-begin)
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter_ns()-begin)/1e6
                stop = time.time()
                assert not engine.has_unfinished_requests() and state["replays"] == 64, state
                outputs = {r.request_id:list(r.outputs[0].token_ids) for r in last}
                tokens = [outputs[k] for k in ids]
                assert len(tokens) == 4 and all(len(x)==65 for x in tokens)
                result = dict(kind='warm' if i==0 else 'measure', mode=active, round=i,
                              begin=start, stop=stop, elapsed_ms=elapsed_ms, steps_ns=spans,
                              ids=tokens, tokens_s=256000/elapsed_ms, replays=state['replays'],
                              captured=state['layers'], input_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest())
                print(json.dumps(result),file=out,flush=True)
                print(active, i, result['tokens_s'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument("dest",type=Path)
    cli.add_argument("weights",type=Path)
    cli.add_argument("--inputs",type=Path,default=Path(__file__).with_name("independent-prompts.json"))
    args = cli.parse_args()
    run(args.weights,args.inputs,args.dest)
