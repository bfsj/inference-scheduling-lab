"""Audit one first-seen 256-token prefix in the real worker, or verify its saved record."""

import argparse
import json
from pathlib import Path
from random import Random


def collect(model):
    from nanovllm.config import Config
    from engine.cpu_prefix_cache import install_cpu_cache, reset_cpu_worker, worker_exchange
    from experiments.cpu_prefix_probe import request, run_case
    from experiments.replica_bench import MeasuredScheduler, PAGE, replicas

    cfg = Config(model, max_num_batched_tokens=4096, max_num_seqs=16,
                 max_model_len=1024, num_kvcache_blocks=4)
    rng = Random(918)  # Same 1-page inputs as cpu_prefix_probe.run_case.
    target = [rng.randrange(16, 5000) for _ in range(PAGE + 17)]
    pressure = [rng.randrange(5001, 9600) for _ in range(3 * PAGE + 17)]
    with replicas([0], model, 4) as (conns, device):
        conn = conns[0]
        hot = run_case(conn, cfg, "hot", 1, 0, None, True)
        teacher = hot["revisit"]["observed"]
        scheduler = MeasuredScheduler(cfg, True)
        restores = []

        def digest(page):
            return worker_exchange(conn, ("prefix_pages", "digest", page))

        def exchange(cmd):
            if cmd[1] == "restore":
                before = digest(cmd[-1])
            ack = worker_exchange(conn, cmd)
            if cmd[1] == "restore":
                restores.append(dict(before=before, after=digest(cmd[-1]), ack=ack))
            return ack

        bm = install_cpu_cache(scheduler, 32, exchange, spill_policy="trial", spill_audit=True)
        prime = request(scheduler, conn, 0, target, 1)
        source = prime["steps"][0]["physical"][0]
        original = digest(source)
        eviction = request(scheduler, conn, 1, pressure, 1)
        after_pressure = digest(source)
        key = bm.compute_hash(target[:PAGE])
        held_as_trial = key in bm.trial.ancestors
        revisit = request(scheduler, conn, 2, target, 4, teacher)
        final = digest(revisit["steps"][0]["physical"][0])
        result = dict(device=device[0], model=model, seed=918, teacher=teacher, hot=hot,
                      shape=[2, cfg.hf_config.num_hidden_layers, PAGE,
                             cfg.hf_config.num_key_value_heads, cfg.hf_config.head_dim],
                      prefix_hash=key, original=original, after_pressure=after_pressure, final=final,
                      trial_before=held_as_trial, trial_after=key in bm.trial.ancestors,
                      prime=prime, pressure=eviction, revisit=revisit, cache=bm.cache_stats(),
                      transfers=bm.transfer_events, policy=bm.policy_events, restores=restores,
                      free_ids=list(bm.free_block_ids), used_ids=sorted(bm.used_block_ids),
                      ref_counts=[b.ref_count for b in bm.blocks])
        reset_cpu_worker(conn)
        return result


def verify(record):
    r = record
    size = 36 * 1024**2
    hot = r["hot"]
    revisit = r["revisit"]
    key = r["prefix_hash"]
    events = [e for e in r["transfers"] if e["page_hash"] == key]
    lifecycle = [e for e in r["policy"] if e.get("page_hash") == key]
    before_after = r["restores"]
    check = dict(
        bf16_page=(r["device"]["dtype"] == "torch.bfloat16" and r["shape"] == [2, 36, 256, 8, 128]
                   and r["device"]["kv_bytes"] == 4 * size and r["cache"]["capacity"] == 32
                   and r["cache"]["page_bytes"] == size),
        source_overwritten=r["original"] != r["after_pressure"],
        full_page_restored=(len(before_after) == 1 and r["original"] == r["final"]
                            == before_after[0]["after"] and before_after[0]["before"] != r["final"]
                            and r["final"]["bytes"] == size and hot["original_sha256"]
                            == hot["final_sha256"] == [r["final"]["sha256"]]),
        target_transfers=([e["direction"] for e in events] == ["D2H", "H2D"]
                          and [e["rid"] for e in events] == [1, 2]
                          and {e["bytes"] for e in events} == {size}
                          and len({(e["epoch"], e["slot"], e["generation"]) for e in events}) == 1),
        promotion=(r["trial_before"] and not r["trial_after"] and r["cache"]["trial_promotions"] == 1
                   and [e["action"] for e in lifecycle] == ["trial_store", "trial_promote"]
                   and [(e["slot"], e["generation"]) for e in lifecycle]
                   == [(e["slot"], e["generation"]) for e in events]),
        worker_hits=(revisit["gpu_hits"] == 0 and revisit["cpu_hits"] == 1
                     and revisit["steps"][0]["cached"] == 256
                     and hot["revisit"]["gpu_hits"] == 1 and hot["revisit"]["cpu_hits"] == 0),
        fixed_history=(len(r["teacher"]) == 4 and r["teacher"] == hot["revisit"]["observed"]
                       == revisit["observed"] == revisit["supplied"]),
        released=(sorted(r["free_ids"]) == [0, 1, 2, 3] and not r["used_ids"]
                  and r["ref_counts"] == [0, 0, 0, 0]),
    )
    if not all(check.values()):
        raise RuntimeError(f"Byte probe failed: {check}")
    print(json.dumps(check, sort_keys=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--verify", type=Path)
    modes.add_argument("--model")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_text()))
    else:
        if args.output is None or args.output.exists():
            p.error("--model requires a fresh --output file")
        record = collect(args.model)
        args.output.write_text(json.dumps(record, indent=2) + "\n")
        verify(record)


if __name__ == "__main__":
    main()
