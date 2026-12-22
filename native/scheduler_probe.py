"""Drive vLLM V1's own scheduler and allocator. No weights or GPU model calls."""
import argparse
import json
from pathlib import Path

import torch
import vllm
import vllm.platforms as platforms
from vllm.platforms.cpu import CpuPlatform

# The CUDA wheel has no CPU model kernels. Only initialise the control plane.
platforms.current_platform = CpuPlatform()

from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.hashing import sha256
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.kv_cache_utils import init_none_hash, get_request_block_hasher
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.request import Request, RequestStatus
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.structured_output import StructuredOutputManager
from replay import TRACE


def build(model, budget, scheduler_cls=Scheduler, *, asynchronous=False):
    cfg = EngineArgs(model=str(model), dtype="bfloat16", max_model_len=1024,
                     enable_prefix_caching=True, enable_chunked_prefill=True,
                     max_num_batched_tokens=budget, max_num_seqs=16,
                     async_scheduling=False, enforce_eager=True).create_engine_config()
    cfg.cache_config.num_gpu_blocks = 1024
    cfg.cache_config.block_size = 16
    spec = FullAttentionSpec(block_size=16, num_kv_heads=8, head_size=128, dtype=torch.bfloat16)
    group = KVCacheGroupSpec([f"model.layers.{i}.self_attn.attn" for i in range(36)],spec)
    # The CPU platform forces sync at construction. Async is only requested in
    # the control-plane tests, with manually retired model-output placeholders.
    if asynchronous:
        cfg.scheduler_config.async_scheduling = True
    return scheduler_cls(cfg, KVCacheConfig(1024, [], [group]), StructuredOutputManager(cfg), 16)


def run(model, budget, trace):
    s = build(model,budget)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16,sha256)
    requests = {}

    def submit(name, tokens, limit=8):
        req = Request(name, tokens, SamplingParams(max_tokens=limit, temperature=0,
                      ignore_eos=True), None, block_hasher=hasher)
        requests[name] = req
        s.add_request(req)

    def step():
        out = s.schedule()
        counts = dict(out.num_scheduled_tokens)
        if not 0 < sum(counts.values()) <= budget:
            raise AssertionError(counts)
        ids = list(counts)
        # Simulate one non-EOS output only if the complete history has been processed.
        emitted = [[20] if requests[k].num_computed_tokens >= requests[k].num_tokens else [] for k in ids]
        s.update_from_output(out, ModelRunnerOutput(ids,{k:i for i,k in enumerate(ids)},emitted))
        return counts

    submit("stream",[77]*19)
    step()
    submit("incoming",[88]*355)
    first = step()
    if first != {"stream":1, "incoming":min(355,budget-1)}:
        raise AssertionError(first)
    s.finish_requests(["stream","incoming"], RequestStatus.FINISHED_ABORTED)
    after_abort = s.kv_cache_manager.usage
    if after_abort != 0 or s.get_num_unfinished_requests():
        raise AssertionError("live KV references after abort")
    # Clear previously generated prefixes before the reuse check.
    if not s.reset_prefix_cache():
        raise AssertionError("cache reset failed")
    submit("seed",[99]*355)
    seed = []
    while requests["seed"].num_output_tokens == 0:
        seed.append(step()["seed"])
    s.finish_requests(["seed"], RequestStatus.FINISHED_ABORTED)
    submit("follow",[99]*352+[100,101,102])
    tail = step()["follow"]
    if tail != 3:
        raise AssertionError(f"Expected 352/355 cached, scheduled {tail}")
    s.finish_requests(["follow"], RequestStatus.FINISHED_ABORTED)
    if not s.reset_prefix_cache():
        raise AssertionError("cache reset failed")
    for req in trace:
        submit(str(req["id"]), req["token_ids"], req["max_tokens"])
    steps = []
    while s.get_num_unfinished_requests():
        steps.append(step())
        if len(steps) > 4096:
            raise AssertionError("stall")
    outputs = {r["id"]: requests[str(r["id"])].num_output_tokens for r in trace}
    if any(outputs[r["id"]] != r["max_tokens"] for r in trace) or s.kv_cache_manager.usage != 0:
        raise AssertionError("incomplete or leaked")
    return dict(budget=budget, mixed_step=first, after_abort=after_abort, seed_prefill=seed,
                cached_followup=355-tail, completed=len(outputs), mock_tokens=sum(outputs.values()),
                iterations=len(steps), scheduled=sum(sum(x.values()) for x in steps), steps=steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    trace = json.loads(TRACE.read_bytes())["requests"]
    results = [run(args.model,b,trace) for b in (128,1024)]
    with args.output.open("x") as f:
        json.dump(dict(vllm=vllm.__version__, mode="mock_model_output", results=results),f,indent=2)
    for r in results:
        print({k:v for k,v in r.items() if k != "steps"})
