"""Run the pre-registered HTTP/SSE capacity grid with one resident GPU worker."""

import argparse
import asyncio
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
import time

from aiohttp import web
from nanovllm.config import Config
from transformers import AutoTokenizer

from engine.event_journal import EventJournal
from engine.stream_api import Service, application
from experiments.replica_bench import receive, replicas


def save(path, data):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def fsinfo(path):
    return subprocess.check_output(
        ["findmnt", "-T", str(path), "-no", "SOURCE,FSTYPE,OPTIONS"], text=True).strip()


def journal_ledger(journal, path):
    """Read after timing, including the four warmups. Keep all event payloads."""
    db = journal.db
    requests = {rid: dict(id=rid, status=status, last_event=last, events=[])
                for rid, status, last in db.execute(
                    "SELECT id,status,last_event FROM requests ORDER BY id")}
    for rid, seq, kind, payload in db.execute(
            "SELECT request_id,seq,kind,payload FROM events ORDER BY request_id,seq"):
        requests[rid]["events"].append(dict(id=seq, event=kind, data=json.loads(payload)))
    return dict(path=str(path), storage=fsinfo(path), mode=db.execute("PRAGMA journal_mode").fetchone()[0],
                synchronous=db.execute("PRAGMA synchronous").fetchone()[0],
                integrity=db.execute("PRAGMA integrity_check").fetchone()[0],
                wal_bytes=Path(str(path)+"-wal").stat().st_size, requests=list(requests.values()))


async def run_case(protocol, args, conn, worker, tok, cfg, phase, rate, rnd, arm, attempt):
    name = f"r{rnd}-rate{rate:g}-{arm}" + (f"-attempt{attempt}" if attempt > 1 else "")
    folder = args.output / ("pilot" if phase == "pilot" else "rounds") / name
    folder.mkdir(parents=True, exist_ok=False)
    journal_path = folder / "events.sqlite"
    journal = EventJournal(journal_path) if arm == "C" else None
    peak = 0
    steps = 0

    def exchange(batch, prefill):
        conn.send((batch, prefill))
        if not conn.poll(60):
            raise TimeoutError("nano-vLLM worker RPC timeout")
        return receive(conn, "tokens")

    async def infer(lane, batch, prefill):
        nonlocal peak, steps
        tokens = sum(s.num_scheduled_tokens for s in batch)
        if lane or tokens > cfg.max_num_batched_tokens:
            raise RuntimeError("unexpected lane or step budget")
        peak = max(peak, tokens)
        steps += 1
        return await asyncio.to_thread(exchange, batch, prefill)

    chunk = None if arm == "A" else protocol["chunk_budget"]
    service = Service(cfg, 1, infer, router="work", limit=protocol["max_active"], chunk_budget=chunk)
    initial = service.metrics()
    entries = len(service.schedulers[0].block_manager.hash_to_block_id)
    if initial["active"] or initial["completed"] or entries or initial["replicas"][0]["free"] != protocol["gpu_pages"]:
        raise RuntimeError("logical cache was not reset")
    runner = web.AppRunner(application(service, tok, journal), access_log=None, handler_cancellation=True)
    config = dict(chunk_budget=chunk, max_num_batched_tokens=cfg.max_num_batched_tokens,
                  max_num_seqs=cfg.max_num_seqs, pages=cfg.num_kvcache_blocks, router=service.router,
                  max_active=service.limit, prefix_cache=True, journal=bool(journal), cpu_pages=0)
    case = dict(phase=phase, rate=rate, round=rnd, arm=arm, attempt=attempt, config=config,
                initial=initial, empty_hash_entries=entries, worker_pid=worker["worker_pid"],
                start_unix_ns=time.time_ns(), folder=str(folder.relative_to(args.output)))
    proc = None
    try:
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        addr, port = runner.addresses[0][:2]
        command = [sys.executable, "-Bs", "-m", "experiments.http_slo_load", "run", "--url",
                   f"http://{addr}:{port}", "--trace", str(args.trace), "--rate", str(rate),
                   "--arm", arm, "--round", str(rnd), "--output", str(folder/"client.json")]
        if phase == "pilot":
            command.extend(["--count", str(protocol["pilot_count"])])
        case["client_command"] = command
        save(folder/"case.json", case)
        with (folder/"client.log").open("w") as log:
            proc = await asyncio.create_subprocess_exec(*command, stdout=log, stderr=subprocess.STDOUT)
            rc = await proc.wait()
        case["end_unix_ns"] = time.time_ns()
        if rc:
            raise RuntimeError(f"{name}: client exit {rc}; see {folder/'client.log'}")
        for _ in range(1000):
            if not service.active:
                break
            await asyncio.sleep(.01)
        case.update(final=service.metrics(), steps_including_warmup=steps, peak_step_tokens=peak)
        if (not case["final"]["healthy"] or case["final"]["active"] or
                case["final"]["replicas"][0]["pinned"] or service.inflight):
            raise RuntimeError("service failed to drain")
        if journal:
            ledger = journal_ledger(journal, journal_path)
            if (ledger["mode"], ledger["synchronous"], ledger["integrity"]) != ("wal", 2, "ok"):
                raise RuntimeError("SQLite durability settings/integrity mismatch")
            save(folder/"journal.json", ledger)
        save(folder/"case.json", case)
        return case
    finally:
        if proc and proc.returncode is None:
            proc.terminate()
            await proc.wait()
        await runner.cleanup()
        if journal:
            journal.close()


def nearest_rank(values, fraction):
    return sorted(values)[math.ceil(len(values)*fraction)-1]


def evaluate(raw, p):
    rows = raw["rows"]
    lags = []
    met = 0
    for row in rows:
        if row["sent_ms"] is not None:
            lags.append(row["sent_ms"] - row["planned_ms"])
        times = row["token_times_ms"]
        if row["outcome"] != "done" or not times:
            continue
        ttft = times[0]-row["planned_ms"]
        max_gap = max((b-a for a,b in zip(times,times[1:])), default=0)
        met += ttft <= p["ttft_limit_ms"] and max_gap <= p["max_gap_limit_ms"]
    timely = (len(lags) == len(rows) and nearest_rank(lags,.95) <= p["max_sent_lag_p95_ms"]
              and max(lags) <= p["max_sent_lag_ms"])
    return dict(client_valid=timely, met=met, arrivals=len(rows), passed=met >= math.ceil(p["min_slo_fraction"]*len(rows)))


async def collect(args, cfg, tok, conn, worker, p):
    grid = []
    async def trio(phase, rate, rnd, order):
        for attempt in (1,2):
            result = {}
            for arm in order:
                case = await run_case(p,args,conn,worker,tok,cfg,phase,rate,rnd,arm,attempt)
                raw = json.loads((args.output/case["folder"]/"client.json").read_bytes())
                metrics = evaluate(raw,p)
                print(phase,rate,rnd,arm,attempt,metrics,flush=True)
                result[arm] = {**metrics,"folder":case["folder"]}
            valid = all(v["client_valid"] for v in result.values())
            grid.append(dict(phase=phase,rate=rate,round=rnd,attempt=attempt,
                             order=list(order),valid=valid,arms=result))
            save(args.output/"grid.json",grid)
            if valid:
                return result
        return None

    if p.get("mode") == "one_rate_followup":
        rate, = p["reference_rates"]
        for rnd, order in enumerate(p["rounds"], 1):
            await trio("followup", rate, rnd, order)
        return

    pilot = await trio("pilot",p["pilot_rate"],1,p["rounds"][0])
    if pilot is None or not all(v["passed"] for v in pilot.values()):
        print("Light-load gate failed. Preserve all observations.",flush=True)
        return
    first_fails = {}
    coarse_results = {}
    async def stage(phase,rate):
        rounds = [await trio(phase,rate,i,order) for i,order in enumerate(p["rounds"],1)]
        if any(outcome is None for outcome in rounds):
            return dict.fromkeys("ABC",None)
        return {arm:all(outcome[arm]["passed"] for outcome in rounds) for arm in "ABC"}
    for rate in p["coarse_rates"]:
        already_bracketed = len(first_fails)==3
        by_arm = await stage("coarse",rate)
        coarse_results[rate] = by_arm
        for arm,value in by_arm.items():
            if value is False:
                first_fails.setdefault(arm,rate)
        if already_bracketed:
            break
    mid = set()
    rates = list(coarse_results)
    for arm,fail in first_fails.items():
        at = rates.index(fail)
        if at and coarse_results[rates[at-1]][arm] is True:
            mid.add((rates[at-1]+fail)/2)
    for rate in sorted(mid):
        await stage("fine",rate)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("output","trace","protocol","model","nano"):
        cli.add_argument("--"+arg,type=Path,required=True)
    args = cli.parse_args()
    for k in vars(args):
        setattr(args,k,getattr(args,k).resolve())
    args.output.mkdir(exist_ok=True)
    if (args.output/"environment.json").exists():
        raise ValueError("Use a fresh output directory")
    p = json.loads(args.protocol.read_bytes())
    cfg = Config(str(args.model), max_num_batched_tokens=128, max_model_len=1024,
                 max_num_seqs=16,num_kvcache_blocks=16)
    tok = AutoTokenizer.from_pretrained(str(args.model),local_files_only=True)
    cfg.eos = tok.eos_token_id
    root = Path(__file__).resolve().parents[1]
    with replicas([0],str(args.model),16) as (conns, metadata):
        worker, = metadata
        if worker["dtype"] != "torch.bfloat16" or os.environ["CUDA_VISIBLE_DEVICES"] != p["uuid"]:
            raise RuntimeError("device or precision mismatch")
        env = dict(worker=worker,python=sys.version,host=platform.node(),os=platform.platform(),
                   packages={n:version(n) for n in ("torch","triton","aiohttp","transformers","flash-attn","xxhash")},
                   model=str(args.model),nano=str(args.nano),cwd=os.getcwd(),storage=fsinfo(args.output),
                   device_uuid=os.environ["CUDA_VISIBLE_DEVICES"],sqlite=sqlite3.sqlite_version,
                   epoch_ns=time.time_ns(),trace_sha256=sha256(args.trace.read_bytes()).hexdigest(),
                   protocol_sha256=sha256(args.protocol.read_bytes()).hexdigest(),
                   source_sha256={str(x.relative_to(root)):sha256(x.read_bytes()).hexdigest() for
                                  sub in ("engine","experiments") for x in sorted((root/sub).glob("*.py"))},
                   nano_sha256={str(x.relative_to(args.nano)):sha256(x.read_bytes()).hexdigest()
                                for x in sorted((args.nano/"nanovllm").rglob("*.py"))})
        save(args.output/"environment.json",env)
        asyncio.run(collect(args,cfg,tok,conns[0],worker,p))


if __name__ == "__main__":
    main()
