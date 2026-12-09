"""Matched single-replica hot / evicted / restored prefix timings on Qwen3-4B."""

import argparse
from itertools import permutations
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

from engine.cpu_prefix_cache import install_cpu_cache, reset_cpu_worker, worker_exchange
from experiments.replica_bench import MeasuredScheduler, PAGE, receive, replicas


def now_ms():
    return perf_counter_ns() / 1e6


def request(scheduler, conn, rid, tokens, output, teacher=None):
    seq = Sequence(tokens, SamplingParams(max_tokens=output, ignore_eos=True))
    seq.rid, seq.arrival = rid, now_ms() / 1000
    scheduler.add(seq)
    observed, times, steps = [], [], []
    start = now_ms()
    while not scheduler.is_finished():
        batch, prefill = scheduler.schedule()
        step_start = now_ms()
        conn.send(("audited_batch", batch, prefill))
        ack = receive(conn, "audited_tokens")
        model_ms = now_ms() - step_start
        if len(batch) != 1 or len(ack["ids"]) != 1:
            raise RuntimeError("expected exactly one sequence in the worker reply")
        steps.append(dict(cached=ack["cached_tokens"][0], cached_pages=ack["cached_page_ids"][0],
                          physical=list(seq.block_table), scheduled=seq.num_scheduled_tokens,
                          model_rpc_ms=model_ms, prefill=prefill))
        predicted = ack["ids"][0]
        before = seq.num_completion_tokens
        selected = teacher[before] if teacher is not None else predicted
        scheduler.postprocess(batch, [selected], prefill)
        if seq.num_completion_tokens > before:
            observed.append(predicted)
            times.append(now_ms() - start)
    return dict(observed=observed, supplied=seq.completion_token_ids, token_ready_ms=times,
                ttft_ms=times[0], steps=steps, gpu_hits=getattr(seq, "last_admission_gpu_pages",
                len(steps[0]["cached_pages"])), cpu_hits=getattr(seq, "last_admission_cpu_pages", 0))


def run_case(conn, config, mode, prefix_pages, trial, teacher, audit=False):
    rng = Random(917 + prefix_pages)
    target = [rng.randrange(16, 5000) for _ in range(prefix_pages*PAGE+17)]
    cold = [rng.randrange(5001, 9600) for _ in range(3*PAGE+17)]
    scheduler = MeasuredScheduler(config, True)
    if mode == "cpu":
        bm = install_cpu_cache(scheduler, 3, lambda cmd: worker_exchange(conn, cmd))
    else:
        reset_cpu_worker(conn)
        bm = scheduler.block_manager
    begin = now_ms()
    prime = request(scheduler, conn, 0, target, 1)
    def digests(table):
        return [worker_exchange(conn, ("prefix_pages", "digest", physical))["sha256"]
                for physical in table[:prefix_pages]]
    original = digests(prime["steps"][0]["physical"]) if audit else None
    pressure = None
    if mode != "hot":
        pressure = request(scheduler, conn, 1, cold, 1)
    revisit = request(scheduler, conn, 2, target, 4, teacher)
    elapsed = now_ms()-begin
    restored = digests(revisit["steps"][0]["physical"]) if audit else None
    if original is not None and mode in ("hot","cpu") and original != restored:
        raise AssertionError("restored complete-page K/V does not match the primed worker bytes")
    expected = {"cpu": (0,prefix_pages), "hot": (prefix_pages,0), "recompute": (0,0)}[mode]
    if (revisit["gpu_hits"], revisit["cpu_hits"]) != expected:
        raise AssertionError((mode, expected, revisit))
    if len(bm.free_block_ids) != 4 or bm.used_block_ids or any(b.ref_count for b in bm.blocks):
        raise AssertionError("physical pages still referenced after completion")
    return dict(trial=trial, prefix_pages=prefix_pages, mode=mode, audit=audit,
                prompt_tokens=len(target), teacher=teacher, prime=prime, pressure=pressure,
                revisit=revisit, elapsed_ms=elapsed, free_pages=len(bm.free_block_ids),
                pinned_pages=len(bm.used_block_ids), original_sha256=original, final_sha256=restored,
                cache=bm.cache_stats() if mode=="cpu" else {}, transfers=getattr(bm, "transfer_events", []))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.rounds < 1:
        p.error("--rounds must be positive")
    a.output.mkdir(parents=True, exist_ok=False)
    cfg = Config(a.model, max_num_batched_tokens=4096, max_num_seqs=16,
                 max_model_len=1024, num_kvcache_blocks=4)
    orders = list(permutations(("hot","recompute","cpu")))
    with replicas([a.device], a.model, 4) as (conns, info):
        if info[0]["dtype"] != "torch.bfloat16" or info[0]["kv_bytes"] != 4*36*1024**2:
            raise RuntimeError(f"unexpected 4B BF16 page shape {info}")
        (a.output/"environment.json").write_text(json.dumps(info, indent=2)+"\n")
        conn, teachers = conns[0], {}
        with (a.output/"audit.jsonl").open("w") as checks:
            for n in (1,2,3):
                baseline = run_case(conn, cfg, "hot", n, 0, None, True)
                teachers[n] = baseline["revisit"]["observed"]
                print(json.dumps(baseline),file=checks,flush=True)
                for mode in ("recompute","cpu"):
                    print(json.dumps(run_case(conn,cfg,mode,n,0,teachers[n],True)),file=checks,flush=True)
        with (a.output/"rounds.jsonl").open("w") as rows:
            for trial in range(a.rounds):
                for n in (1,2,3):
                    for mode in orders[(trial+n-1)%len(orders)]:
                        row = run_case(conn,cfg,mode,n,trial+1,teachers[n])
                        print(json.dumps(row),file=rows,flush=True)
        reset_cpu_worker(conn)


if __name__ == "__main__":
    main()
