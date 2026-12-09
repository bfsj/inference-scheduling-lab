"""Paired real-worker replay for spill admission, keeping the old work router."""

import argparse
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

from engine.workload import Request, fingerprint
from experiments.tiered_study import BUDGET, GAP_MS, TTFT_MS, environment, session_trace, write_json


ARMS = ("off", "all", "selective")
ORDERS = (("off", "all", "selective"), ("all", "selective", "off"),
          ("selective", "off", "all"), ("selective", "all", "off"))
ROOT = Path(__file__).resolve().parents[1]
WINDOW = 32
HOST_PAGES = 32
EXTERNAL_PAGES = 160
MAX_CONTEXT = 40960


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def workload(name, directory):
    if name == "tickets":
        trace, replies, tags = session_trace(17)
        return trace, replies, [dict(id=r.id, arrival_ms=r.arrival_ms, accepted=True, **tag)
                                for r, tag in zip(trace, tags, strict=True)]
    from experiments.mooncake_trace import TraceRequest

    trace, replies, arrivals = [], {}, []
    with (directory / (name + "-window.jsonl")).open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            rid = row["line_id"]
            n, out = row["input_length"], row["output_length"]
            ok = min(n, out) > 0 and n + out <= MAX_CONTEXT
            arrivals.append(dict(id=rid, arrival_ms=row["arrival_ms"], accepted=ok,
                                 input_length=n, output_length=out,
                                 reason=None if ok else "outside frozen positive/context bounds"))
            if ok:
                mapped = TraceRequest.from_window(row)
                ids, output = tuple(mapped.tokens()), list(mapped.output_tokens())
                if len(ids) != n or len(output) != out:
                    raise ValueError("trace conversion changed an accepted request length")
                cohort = "return" if row["runnable_known_prefix_pages"] > 0 else "cold"
                trace.append(Request(rid, row["arrival_ms"], cohort, ids, out))
                replies[rid] = output
    if not trace:
        raise ValueError("no executable request in frozen window")
    return trace, replies, arrivals


def run(args, *, arms=ARMS, orders=ORDERS):
    from nanovllm.config import Config
    from experiments.replica_bench import replay, replicas

    model = args.model.resolve()
    name = args.dataset
    max_context = 1024 if name == "tickets" else MAX_CONTEXT
    pages_list = (8, 24) if name == "tickets" else (EXTERNAL_PAGES,)
    trace, replies, arrivals = workload(name, args.windows)
    fingerprint_ids = fingerprint(trace)
    args.out.mkdir(exist_ok=False)
    write_json(args.out / "arrivals.json", arrivals)
    env = environment(model, pages_list, HOST_PAGES)
    env.update(dataset=name, max_context=max_context, arms=arms, round_orders=orders,
               router="work", scheduler="guarded", spill_window=WINDOW, min_observations=2,
               chunk_budget=BUDGET, trace_sha256=fingerprint_ids, output_caps_preserved=True,
               data_file_sha256=(None if name == "tickets" else digest(args.windows/(name+"-window.jsonl"))),
               preflight_rejections=sum(not row["accepted"] for row in arrivals),
               start_unix=time.time(), page_bytes=36*1024**2)
    write_json(args.out / "environment.json", env)

    def run_arm(arm, requests, forced, rows):
        return replay(requests, conns, cfg, "guarded", "work", TTFT_MS, GAP_MS, rows=rows,
                      record_times=True, chunk_budget=BUDGET, audit_admission=True,
                      cpu_pages=0 if arm == "off" else HOST_PAGES,
                      spill_policy="all" if arm == "off" else arm,
                      spill_window=WINDOW, spill_audit=True, forced_outputs=forced, timeout_s=1200)

    for pages in pages_list:
        cfg = Config(str(model), max_num_batched_tokens=BUDGET, max_model_len=max_context,
                     max_num_seqs=16, num_kvcache_blocks=pages)
        hf = cfg.hf_config
        if (hf.num_hidden_layers, hf.num_key_value_heads, hf.head_dim, str(hf.dtype)) != (
                36, 8, 128, "torch.bfloat16"):
            raise ValueError("requires Qwen3-4B BF16 model")
        with replicas([0,1], str(model), pages, max_model_len=max_context) as (conns, cards):
            if any("4090" not in c["gpu"] or c["max_model_len"] != max_context
                   or c["kv_bytes"] != pages * env["page_bytes"] for c in cards):
                raise ValueError(f"unexpected replica configuration: {cards}")
            write_json(args.out / f"devices-{pages}.json", cards)
            warm, generated, _ = session_trace(17)
            warm = warm[:8]
            for arm in arms:
                run_arm(arm, warm, {r.id:generated[r.id] for r in warm}, [])
            for trial, order in enumerate(orders, 1):
                for arm in order:
                    rows = []
                    start = time.time()
                    stats, output = run_arm(arm, trace, replies, rows)
                    end = time.time()
                    if output != [replies[r.id] for r in trace]:
                        raise ValueError("forced history differs across arms")
                    # The benchmark clock starts at the first original arrival. All marked
                    # out-of-domain arrivals are accounted for, even if the last is a reject.
                    wall_ms = max(stats["elapsed_ms"], max(a["arrival_ms"] for a in arrivals))
                    gap = env["preflight_rejections"]
                    stats.update(arrived=len(arrivals), context_rejected=gap,
                                 service_rejected=stats["rejected"], rejected=stats["rejected"]+gap,
                                 replay_wall_ms=wall_ms, goodput_req_s=stats["slo_met"]*1000/wall_ms,
                                 slo_fraction=stats["slo_met"]/len(arrivals))
                    payload = dict(dataset=name, pages=pages, arm=arm, trial=trial,
                                   trace_sha256=fingerprint_ids, start_unix=start, end_unix=end,
                                   stats=stats, rows=rows)
                    dest = args.out / f"{pages}-{trial}-{arm}.json.gz"
                    with gzip.open(dest, "xt", encoding="utf8") as stream:
                        json.dump(payload, stream, separators=(",", ":"))
                    print(name, dest.name, stats["slo_met"], len(arrivals), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default=os.environ.get("SELECTIVE_DATASET","tickets"),
                   choices=("tickets","conversation","toolagent"))
    p.add_argument("--windows", type=Path, default=ROOT/"results/selective-spill/trace")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--model", type=Path, default=Path(os.environ.get("MODEL","/data/optics/JD/SN/models/Qwen3-4B")))
    run(p.parse_args())
