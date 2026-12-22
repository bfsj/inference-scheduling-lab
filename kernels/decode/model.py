"""One offline vLLM engine. Replace only the pure decode call in this process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
import torch
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
from dot4 import GQA


def run(model, inputs, dest, control):
    prompts = [dict(prompt_token_ids=r['input_ids']) for r in json.loads(inputs.read_bytes())]
    assert [len(p['prompt_token_ids']) for p in prompts] == [1024, 987, 950, 913]
    llm = LLM(model=str(model.resolve()), seed=107, tensor_parallel_size=1,
              dtype="bfloat16", enforce_eager=True, attention_config={"backend":"FLASH_ATTN"},
              block_size=16, max_num_seqs=4, max_model_len=1152, max_num_batched_tokens=4096,
              enable_prefix_caching=False, async_scheduling=False, gpu_memory_utilization=.72,
              generation_config="vllm", disable_log_stats=True, skip_tokenizer_init=True)
    engine = llm.llm_engine
    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=65, detokenize=False,
                            output_kind=RequestOutputKind.CUMULATIVE)
    original = FlashAttentionImpl.forward
    counts = {}
    metrics = {}
    kernels = {'dot': GQA(True), 'broadcast': GQA(False)}

    def dispatch(self, layer, query, key, value, kv_cache, attn_metadata,
                 output, output_scale=None, output_block_scale=None):
        md = attn_metadata
        if md is None or md.max_query_len != 1:
            return original(self, layer, query, key, value, kv_cache, md,
                            output, output_scale, output_block_scale)
        # The plugin is deliberately restricted to this model and workload.
        # Cache writes, positions, RoPE, prefill and sampling stay in vLLM.
        b = md.num_actual_tokens
        assert b == query.size(0) == md.seq_lens.size(0) == 4
        assert md.causal is True and self.sliding_window == (-1, -1)
        assert md.mm_prefix_query_range_tensor is None and md.rswa_prefix_lens is None
        assert self.vllm_flash_attn_version == 2 and self.alibi_slopes is None
        assert output_scale is output_block_scale is None and not self.logits_soft_cap
        assert abs(self.scale-128**-.5) < 1e-8
        counts[active] += 1
        if not metrics:
            metrics.update(kv_shape=list(kv_cache.shape), kv_stride=list(kv_cache.stride()),
                           q_stride=list(query.stride()), table_stride=list(md.block_table.stride()),
                           fa_version=self.vllm_flash_attn_version, dtype=str(query.dtype))
        if active == 'vllm_fa2':
            return original(self, layer, query, key, value, kv_cache, md,
                            output, output_scale, output_block_scale)
        k, v = kv_cache.transpose(1, 2).split(128, -1)
        return kernels[active](query, k, v, md.block_table, md.seq_lens, output, md.max_seq_len)

    with patch.object(FlashAttentionImpl, "forward", dispatch), dest.open('x') as out:
        for i in range(7 if control else 9):
            modes = ('stock', 'dot', 'broadcast') if control else ('vllm_fa2', 'dot')
            j = (i-1)//2 if control and i else 0
            choices = modes[j:] + modes[:j]
            for active in (choices if i % 2 else choices[::-1]):
                # Restore the upstream method for the entire uninstrumented arm.
                FlashAttentionImpl.forward = original if active == 'stock' else dispatch
                counts[active] = 0
                ids = [f'{i}-{active}-{j}' for j in range(4)]
                for req, prompt in zip(ids, prompts):
                    engine.add_request(req, prompt, params)
                first = engine.step()
                probe = [(r.request_id, len(r.outputs[0].token_ids)) for r in first]
                assert len(first) == 4 and all(n == 1 for _,n in probe), probe
                assert counts[active] == 0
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
                assert not engine.has_unfinished_requests()
                assert counts[active] == (0 if active == 'stock' else 36 * 64)
                outputs = {r.request_id:list(r.outputs[0].token_ids) for r in last}
                tokens = [outputs[k] for k in ids]
                assert len(tokens) == 4 and all(len(x)==65 for x in tokens)
                result = dict(kind='warm' if i == 0 else 'measure', mode=active, round=i,
                              begin=start, stop=stop, elapsed_ms=elapsed_ms, steps_ns=spans,
                              ids=tokens, tokens_s=256000/elapsed_ms, calls=counts[active], **metrics,
                              input_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest())
                print(json.dumps(result),file=out,flush=True)
                print(active, i, result['tokens_s'], metrics,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("dest", type=Path)
    cli.add_argument("weights", type=Path)
    cli.add_argument("--inputs",type=Path,default=Path(__file__).with_name("independent-prompts.json"))
    cli.add_argument("--control",action="store_true",help="unwrapped Flash vs broadcast and dot")
    args = cli.parse_args()
    run(args.weights,args.inputs,args.dest,args.control)
