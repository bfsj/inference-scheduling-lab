"""Paired HTTP/SSE measurement for a frozen mixture of output lengths."""
import argparse
import asyncio
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sqlite3
import sys
import time

from nanovllm.config import Config
from transformers import AutoTokenizer

from experiments.replica_bench import replicas
from experiments.run_http_slo import evaluate, fsinfo, run_case, save


def overlaps(rows, long_ids):
    long_streams = {r["id"]:r["token_times_ms"] for r in rows
                    if r["id"] in long_ids and len(r["token_times_ms"]) >= 2}
    return {r["id"]:[i for i,times in long_streams.items()
                     if times[0] < r["planned_ms"] < times[-1]]
            for r in rows if r["id"]-1 in long_ids}


async def measure(args, cfg, tokenizer, connection, worker, protocol):
    grid, coverage = [], {}
    async def rate_stage(phase, rate):
        counts = []
        for rnd, order in enumerate(protocol["order_by_rate"][str(rate)], 1):
            count = None
            for attempt in (1,2):
                outcomes, streams = {}, {}
                for arm in order:
                    case = await run_case(protocol,args,connection,worker,tokenizer,cfg,
                                          phase,rate,rnd,arm,attempt)
                    raw = json.loads((args.output / case["folder"] / "client.json").read_bytes())
                    metrics = evaluate(raw,protocol)
                    outcomes[arm] = dict(metrics,folder=case["folder"])
                    streams[arm] = overlaps(raw["rows"],set(protocol["long_ids"]))
                    print(phase,rate,rnd,arm,attempt,metrics,flush=True)
                common = sorted(i for i in streams["A"] if streams["A"][i] and streams["B"][i])
                valid = all(arm["client_valid"] for arm in outcomes.values())
                grid.append(dict(phase=phase,rate=rate,round=rnd,attempt=attempt,
                                 order=list(order),arms=outcomes,valid=valid,
                                 common_overlap_ids=common,overlap_long_stream_ids=streams))
                save(args.output / "grid.json",grid)
                if valid:
                    count = len(common)
                    break
            counts.append(count)
        coverage[str(rate)] = counts
    for rate in protocol["rates"]:
        await rate_stage("mixed_length",rate)
    covered = any(all(x is not None and x >= protocol["min_common_overlap"] for x in coverage[str(r)])
                  for r in protocol["coverage_trigger_rates"])
    save(args.output / "coverage-decision.json",dict(coverage=coverage,run_followup=not covered))
    if not covered:
        await rate_stage("overlap_followup",protocol["followup_rate"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output","model","nano","trace","protocol"):
        parser.add_argument("--"+key,required=True,type=lambda value:Path(value).resolve())
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    if (args.output/"environment.json").exists():
        raise FileExistsError("use a fresh run directory")
    p = json.loads(args.protocol.read_bytes())
    trace = json.loads(args.trace.read_bytes())
    long_ids = set(p["long_ids"])
    if (len(trace["requests"]) != p["count"] or any(
            r["max_tokens"] != (p["long_max_tokens"] if r["id"] in long_ids else p["short_max_tokens"])
            for r in trace["requests"]) or any(r["max_tokens"]!=8 for r in trace["warmup"])):
        raise ValueError("trace and frozen output budgets disagree")
    cfg = Config(str(args.model),max_num_batched_tokens=p["chunk_budget"],
                 max_model_len=p["context_limit"],max_num_seqs=p["max_num_seqs"],
                 num_kvcache_blocks=p["gpu_pages"])
    tokenizer = AutoTokenizer.from_pretrained(str(args.model),local_files_only=True)
    cfg.eos = tokenizer.eos_token_id
    source = Path(__file__).resolve().parents[1]
    with replicas([0],str(args.model),p["gpu_pages"]) as (connections,metadata):
        worker, = metadata
        if worker["dtype"] != p["dtype"] or os.environ["CUDA_VISIBLE_DEVICES"] != p["uuid"]:
            raise RuntimeError("worker device or dtype mismatch")
        save(args.output/"environment.json", dict(worker=worker,python=sys.version,host=platform.node(),
             os=platform.platform(),packages={name:version(name) for name in
             ("torch","triton","aiohttp","transformers","flash-attn","xxhash")},
             model=str(args.model),nano=str(args.nano),cwd=os.getcwd(),storage=fsinfo(args.output),
             device_uuid=p["uuid"],sqlite=sqlite3.sqlite_version,epoch_ns=time.time_ns(),
             trace_sha256=sha256(args.trace.read_bytes()).hexdigest(),
             protocol_sha256=sha256(args.protocol.read_bytes()).hexdigest(),
             source_sha256={str(f.relative_to(source)):sha256(f.read_bytes()).hexdigest()
                            for sub in ("engine","experiments") for f in sorted((source/sub).glob("*.py"))},
             nano_sha256={str(f.relative_to(args.nano)):sha256(f.read_bytes()).hexdigest()
                          for f in sorted((args.nano/"nanovllm").rglob("*.py"))}))
        asyncio.run(measure(args,cfg,tokenizer,connections[0],worker,p))


if __name__ == "__main__":
    main()
