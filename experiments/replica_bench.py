"""Open-loop, single-host benchmark for independent nano-vLLM replicas."""

import argparse
import hashlib
import json
import multiprocessing as mp
import random
from collections import deque
from contextlib import contextmanager
from itertools import islice
from multiprocessing.connection import wait
from pathlib import Path
from time import monotonic, sleep

from nanovllm.config import Config
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

from engine.chunked_prefill import schedule_chunks
from engine.capacity_routing import capacity_decision
from engine.nano_worker import worker
from experiments.replay import p95
from engine.workload import Request, fingerprint


PAGE = 256


def traffic(count, seed, mixed, interval_ms):
    rng = random.Random(seed)
    trace = []
    for i in range(count):
        common = rng.random() < 0.70
        template = rng.randrange(3)
        hot = mixed and common
        prefix = (100 + template if hot else 1000 + i,) * PAGE
        suffix = tuple(rng.randrange(10, 100) for _ in range(rng.randint(244, 255)))
        trace.append(Request(i, i // 8 * interval_ms, "hot" if hot else "cold",
                             prefix + suffix, rng.randint(8, 16)))
    return trace


class GuardBlocks(BlockManager):
    def __init__(self, config, running):
        super().__init__(config.num_kvcache_blocks, PAGE)
        self.running = running

    def can_allocate(self, seq):
        hits = super().can_allocate(seq)
        reserve = sum(len(s) >= len(s.block_table) * PAGE for s in self.running)
        if hits < 0 or not reserve:
            return hits
        pinned, h = 0, -1
        for index in range(hits):
            h = self.compute_hash(seq.block(index), h)
            pinned += self.hash_to_block_id[h] in self.used_block_ids
        return hits if seq.num_blocks - pinned + reserve <= len(self.free_block_ids) else -1


class MeasuredScheduler(Scheduler):
    def __init__(self, config, guarded, chunk_budget=None):
        super().__init__(config)
        self.guarded = guarded
        self.preemptions = 0
        if chunk_budget is not None and not 1 <= chunk_budget <= config.max_num_batched_tokens:
            raise ValueError("chunk_budget must fit within max_num_batched_tokens")
        self.chunk_budget = chunk_budget
        if guarded:
            self.block_manager = GuardBlocks(config, self.running)

    def preempt(self, seq):
        self.preemptions += 1
        seq.admission_epoch = getattr(seq, "admission_epoch", 0) + 1
        super().preempt(seq)

    def prefer_cached_waiter(self):
        if self.guarded and self.waiting:
            head = self.waiting[0]
            if not head.block_table and monotonic() - head.arrival < 0.1:
                candidates = list(islice(self.waiting, 8))
                best = max(candidates, key=self.block_manager.can_allocate)
                self.waiting.remove(best)
                self.waiting.appendleft(best)

    def schedule(self):
        if self.chunk_budget is not None:
            return schedule_chunks(self, self.chunk_budget)
        self.prefer_cached_waiter()
        return super().schedule()


def destination(mode, rid, loads, cached):
    if mode == "rr":
        return rid % len(loads)
    least = min(range(len(loads)), key=lambda i: (loads[i], (i-rid) % len(loads)))
    if mode == "affinity":
        matches = [i for i, hit in enumerate(cached) if hit and loads[i] <= loads[least] + 1]
        if matches:
            return min(matches, key=lambda i: (loads[i], (i-rid) % len(loads)))
    return least


def route_request(mode, rid, loads, schedulers, prefix, key, length):
    if mode == "capacity":
        if len(prefix) != length:
            raise ValueError("capacity routing requires the complete prompt")
        return capacity_decision(rid, loads, schedulers, prefix)["lane"]
    if mode in ("rr", "least"):
        return destination(mode, rid, loads, ())
    cached = []
    for scheduler in schedulers:
        bm = scheduler.block_manager
        # Upstream always computes the last prompt block to produce its logits.
        page = bm.hash_to_block_id.get(key) if length > PAGE and len(prefix) == PAGE else None
        cached.append(page is not None and bm.blocks[page].token_ids == prefix)
    if mode == "affinity":
        return destination(mode, rid, loads, cached)
    if mode != "work":
        raise ValueError(f"unknown router {mode}")
    # Fixed heuristic in equivalent input tokens. Only current state and declared
    # output caps are visible; the actual stopping position is unknown.
    scores = []
    for scheduler, hit in zip(schedulers, cached):
        work = length - PAGE * hit
        for seq in (*scheduler.waiting, *scheduler.running):
            prefill = max(0, len(seq) - seq.num_cached_tokens)
            decode = min(24, max(0, seq.max_tokens - seq.num_completion_tokens))
            work += prefill + 16 * decode
        scores.append(work)
    return min(range(len(scores)), key=lambda i: (scores[i], loads[i], (i-rid) % len(scores)))


class Ingress:
    """One bounded-by-caller FIFO before replica assignment for both serving paths."""

    def __init__(self, mode):
        self.mode = mode
        self.waiting = deque()

    def put(self, seq, schedulers, lanes):
        """Record what a later arrival saw, even behind an older blocked head."""
        if self.waiting:
            seq.route_queue_ahead = len(self.waiting)
            candidates = [schedulers[i] for i in lanes]
            loads = [len(s.waiting) + len(s.running) for s in candidates]
            seq.route_arrival = capacity_decision(seq.rid, loads, candidates, seq.token_ids)
            seq.route_arrival["lanes"] = list(lanes)
            self.waiting.append(seq)
            return []
        self.waiting.append(seq)
        return self.drain(schedulers, lanes)

    def drain(self, schedulers, lanes):
        placed = []
        candidates = [schedulers[i] for i in lanes]
        while self.waiting and lanes:
            seq = self.waiting[0]
            loads = [len(s.waiting) + len(s.running) for s in candidates]
            if self.mode == "capacity":
                decision = capacity_decision(seq.rid, loads, candidates, seq.token_ids)
                decision["lanes"] = list(lanes)
                if not hasattr(seq, "route_arrival"):
                    seq.route_arrival = decision
                index = decision["lane"]
                if index is None:
                    # Retry the oldest request after a worker has retired a step.
                    # Younger arrivals cannot repeatedly consume the released slots.
                    break
            else:
                prefix = seq.token_ids[:PAGE]
                key = seq.route_key
                index = route_request(self.mode, seq.rid, loads, candidates, prefix, key, len(seq))
                decision = {"lane": index, "lanes": list(lanes)}
                if self.mode in ("work", "affinity"):
                    bm = candidates[index].block_manager
                    page = bm.hash_to_block_id.get(key) if len(seq) > PAGE else None
                    decision["first_page_hit"] = int(
                        page is not None and bm.blocks[page].token_ids == prefix)
                seq.route_arrival = decision
            seq.lane = lanes[index]
            seq.route_decision = decision
            seq.placed_at = monotonic()
            schedulers[seq.lane].add(seq)
            self.waiting.popleft()
            placed.append(seq)
        return placed


def acknowledge_admission(seq, observation, row, size):
    """First real worker response per allocation, including after preemption."""
    epoch = getattr(seq, "admission_epoch", 0)
    if getattr(seq, "ack_epoch", None) == epoch or not seq.is_prefill:
        return
    tokens = observation["cached_tokens"][row]
    ids = observation["cached_page_ids"][row]
    cpu = getattr(seq, "last_admission_cpu_pages", 0)
    gpu = getattr(seq, "last_admission_gpu_pages", tokens // size)
    if tokens != (cpu + gpu) * size or ids != list(seq.block_table[:len(ids)]) or len(ids) != cpu + gpu:
        raise AssertionError("worker cache view does not match acknowledged page allocation")
    decision = seq.route_decision
    if epoch:
        reason = "readmission after preemption; no new route decision"
    elif "candidates" in decision:
        selected = decision["candidates"][decision["lane"]]
        expected = (selected["gpu_pinned_hits"] + selected["gpu_reclaimable_hits"],
                    selected["cpu_hits"])
        if expected == (gpu, cpu):
            reason = "matched"
        elif sum(expected) > gpu + cpu:
            reason = "previously observed contiguous prefix lost before allocation"
        elif sum(expected) < gpu + cpu:
            reason = "additional contiguous prefix became reusable before allocation"
        else:
            reason = "same contiguous length; residency changed before allocation"
    elif "first_page_hit" in decision:
        expected = (decision["first_page_hit"], 0)
        reason = "matched" if expected == (gpu, cpu) else "one-page GPU estimate; admission checks all tiers/pages"
    else:
        reason = "router does not estimate cache hits"
    record = dict(gpu_hit_pages=gpu, cpu_hit_pages=cpu, worker_cached_tokens=tokens,
                  worker_cached_page_ids=ids, hit_difference_reason=reason)
    if not hasattr(seq, "admission_record"):
        seq.admission_record = record
        seq.admission_history = []
    seq.admission_history.append({"epoch": epoch, **record})
    seq.ack_epoch = epoch


def receive(conn, expected):
    kind, data = conn.recv()
    if kind != expected:
        raise RuntimeError(f"expected {expected}, received {kind}: {data}")
    return data


def verdict(first_ms, max_gap_ms, first_limit, gap_limit):
    if first_ms > first_limit:
        return "both" if max_gap_ms > gap_limit else "ttft_only"
    return "gap_only" if max_gap_ms > gap_limit else "met"


def replay(trace, conns, config, policy, routing, ttft_limit, gap_limit, rows=None, *,
           chunk_budget=None, record_times=False, cpu_pages=0, forced_outputs=None,
           audit_admission=False, spill_policy="all", spill_window=32, spill_audit=False,
           timeout_s=300):
    if timeout_s <= 0:
        raise ValueError("replay timeout must be positive")
    if forced_outputs is not None and (set(forced_outputs) != {r.id for r in trace} or
            any(len(forced_outputs[r.id]) != r.output_tokens for r in trace)):
        raise ValueError("forced_outputs must specify exactly the output budget for each request")
    if routing == "capacity" and any(
        len(r.prompt) + r.output_tokens > min(config.max_model_len, PAGE * config.num_kvcache_blocks)
        for r in trace
    ):
        raise ValueError("a trace request exceeds the configured single-replica capacity")
    schedulers = [MeasuredScheduler(config, policy == "guarded", chunk_budget) for _ in conns]
    if cpu_pages < 0:
        raise ValueError("cpu_pages must be non-negative")
    for scheduler, conn in zip(schedulers, conns):
        if cpu_pages:
            from engine.cpu_prefix_cache import install_cpu_cache, worker_exchange
            install_cpu_cache(scheduler, cpu_pages, lambda msg, c=conn: worker_exchange(c, msg),
                              spill_policy=spill_policy, spill_window=spill_window, spill_audit=spill_audit)
        elif getattr(conn, "cpu_cache_active", False):
            from engine.cpu_prefix_cache import reset_cpu_worker
            reset_cpu_worker(conn)
    audited = audit_admission or bool(cpu_pages) or routing == "capacity" or forced_outputs is not None
    ingress = Ingress(routing)
    totals = [0] * len(conns)
    lane_admissions = [0] * len(conns)
    pending = {}
    events, outputs = {}, {}
    requests = {}
    cursor = hits = recomputed = peak_batch = 0
    mixed_batches = mixed_decode_tokens = mixed_prefill_tokens = 0
    partial_prefill_chunks = max_scheduled_tokens = 0
    # Hash prompt keys before starting the service clock (tokenized ingress).
    key_hash = [BlockManager.compute_hash(r.prompt[:PAGE]) for r in trace]
    start = monotonic()
    while len(outputs) < len(trace):
        now = monotonic()
        if now - start > timeout_s:
            raise TimeoutError(f"replay exceeded {timeout_s} seconds")
        while cursor < len(trace) and trace[cursor].arrival_ms <= (now-start)*1000:
            r = trace[cursor]
            seq = Sequence(list(r.prompt), SamplingParams(max_tokens=r.output_tokens, ignore_eos=True))
            seq.rid = r.id
            seq.arrival = start + r.arrival_ms / 1000
            seq.high_water = 0
            seq.submitted = None
            seq.route_key = key_hash[cursor]
            seq.prefill_tokens = seq.recomputed = 0
            seq.model_argmax_ids = []
            for placed in ingress.put(seq, schedulers, range(len(schedulers))):
                totals[placed.lane] += 1
            requests[r.id] = seq
            events[r.id] = []
            cursor += 1
        if ingress.waiting:
            for placed in ingress.drain(schedulers, range(len(schedulers))):
                totals[placed.lane] += 1
        for idx, conn in enumerate(conns):
            scheduler = schedulers[idx]
            if conn in pending or scheduler.is_finished():
                continue
            batch, prefill = scheduler.schedule()
            peak_batch = max(peak_batch, len(batch))
            if chunk_budget is not None:
                step_tokens = sum(s.num_scheduled_tokens for s in batch)
                decodes = sum(not s.is_prefill for s in batch)
                max_scheduled_tokens = max(max_scheduled_tokens, step_tokens)
                if prefill and decodes:
                    mixed_batches += 1
                    mixed_decode_tokens += decodes
                    mixed_prefill_tokens += step_tokens - decodes
                partial_prefill_chunks += sum(
                    s.is_prefill and s.num_cached_tokens + s.num_scheduled_tokens < len(s) for s in batch)
            for seq in batch:
                if seq.submitted is None:
                    seq.submitted = monotonic()
                    hits += int(seq.is_prefill and seq.num_cached_tokens >= PAGE)
            conn.send(("audited_batch", batch, prefill) if audited else (batch, prefill))
            pending[conn] = (idx, batch, prefill)
        delay = max(0, start + trace[cursor].arrival_ms/1000 - monotonic()) if cursor < len(trace) else 1
        if not pending:
            if ingress.waiting:
                raise RuntimeError("no active requests can release capacity for the ingress head")
            sleep(min(0.05, delay))
            continue
        for conn in wait(list(pending), timeout=min(delay, 1)):
            idx, batch, prefill = pending.pop(conn)
            if audited:
                receipt = receive(conn, "audited_tokens")
                ids = list(receipt["ids"])
                for row, seq in enumerate(batch):
                    prior_epoch = getattr(seq, "ack_epoch", None)
                    acknowledge_admission(seq, receipt, row, PAGE)
                    if getattr(seq, "ack_epoch", None) != prior_epoch:
                        seq.admission_history[-1]["lane_order"] = lane_admissions[idx]
                        lane_admissions[idx] += 1
            else:
                ids = receive(conn, "tokens")
            before = [s.num_completion_tokens for s in batch]
            for row, seq in enumerate(batch):
                if seq.is_prefill:
                    repeated = min(seq.num_scheduled_tokens, max(0, seq.high_water-seq.num_cached_tokens))
                    recomputed += repeated
                    seq.recomputed += repeated
                    seq.prefill_tokens += seq.num_scheduled_tokens
                seq.high_water = max(seq.high_water, seq.num_cached_tokens + seq.num_scheduled_tokens)
                if seq.num_cached_tokens + seq.num_scheduled_tokens == len(seq):
                    if audited:
                        seq.model_argmax_ids.append(ids[row])
                    if forced_outputs is not None:
                        ids[row] = forced_outputs[seq.rid][before[row]]
            schedulers[idx].postprocess(batch, ids, prefill)
            at = (monotonic()-start)*1000
            for seq, n in zip(batch, before):
                if seq.num_completion_tokens > n:
                    events[seq.rid].append(at)
                if seq.is_finished:
                    outputs[seq.rid] = (seq.completion_token_ids, (seq.submitted-seq.arrival)*1000)
    elapsed = max(t[-1] for t in events.values())
    first = [events[r.id][0]-r.arrival_ms for r in trace]
    gaps = [[b-a for a,b in zip(times,times[1:])] for times in (events[r.id] for r in trace)]
    categories = dict.fromkeys(("met", "ttft_only", "gap_only", "both"), 0)
    for r, ttft, intervals in zip(trace, first, gaps):
        gap = max(intervals, default=0)
        outcome = verdict(ttft, gap, ttft_limit, gap_limit)
        categories[outcome] += 1
        if rows is not None:
            rows.append(dict(id=r.id, cohort=r.cohort, arrival_ms=r.arrival_ms,
                             input_tokens=len(r.prompt), generated=len(outputs[r.id][0]),
                             wait_ms=outputs[r.id][1], ttft_ms=ttft, max_gap_ms=gap, slo=outcome))
            if record_times:
                rows[-1]["token_times_ms"] = events[r.id]
            if audited:
                seq = requests[r.id]
                rows[-1].update(lane=seq.lane, route={"arrival": seq.route_arrival,
                                "assigned": seq.route_decision,
                                "fifo_ahead": getattr(seq, "route_queue_ahead", 0),
                                "placement_ms": (seq.placed_at - seq.arrival) * 1000},
                                model_argmax_ids=seq.model_argmax_ids, prefill_tokens=seq.prefill_tokens,
                                recomputed_tokens=seq.recomputed, admissions=seq.admission_history,
                                **seq.admission_record)
    passed = categories["met"]
    tokens = [outputs[r.id][0] for r in trace]
    if any(len(t) != r.output_tokens for t,r in zip(tokens,trace)):
        raise AssertionError("incomplete generation")
    stats = dict(replicas=len(conns), admission=policy, router=routing, per_replica=totals,
                 elapsed_ms=elapsed, completed=len(outputs), req_s=len(trace)*1000/elapsed,
                 slo_met=passed, goodput_req_s=passed*1000/elapsed, ttft_p95_ms=p95(first),
                 itl_p95_ms=p95([v for g in gaps for v in g]), first_admission_hits=hits,
                 cold_wait_p95_ms=p95([outputs[r.id][1] for r in trace if r.cohort == "cold"]),
                 slo_breakdown=categories, peak_batch=peak_batch, preemptions=sum(s.preemptions for s in schedulers),
                 recomputed_tokens=recomputed)
    if chunk_budget is not None:
        stats.update(chunk_budget=chunk_budget, mixed_batches=mixed_batches,
                     mixed_decode_tokens=mixed_decode_tokens, mixed_prefill_tokens=mixed_prefill_tokens,
                     partial_prefill_chunks=partial_prefill_chunks, max_scheduled_tokens=max_scheduled_tokens)
    if audited:
        admissions = [a for seq in requests.values() for a in seq.admission_history]
        stats.update(accepted=len(trace), rejected=0, cancelled=0, cpu_pages=cpu_pages,
                     total_admissions=len(admissions),
                     all_admissions_gpu_hit_pages=sum(a["gpu_hit_pages"] for a in admissions),
                     all_admissions_cpu_hit_pages=sum(a["cpu_hit_pages"] for a in admissions),
                     forced_outputs=forced_outputs is not None,
                     cpu_cache_by_replica=[s.block_manager.cache_stats() if cpu_pages else {}
                                           for s in schedulers],
                     transfer_events_by_replica=[s.block_manager.transfer_events if cpu_pages else []
                                                 for s in schedulers])
        if spill_audit:
            stats.update(spill_policy=spill_policy if cpu_pages else "off", spill_window=spill_window,
                         spill_events_by_replica=[s.block_manager.policy_events if cpu_pages else []
                                                  for s in schedulers])
    return stats, tokens


@contextmanager
def replicas(devices, model, pages, max_model_len=1024):
    ctx = mp.get_context("spawn")
    conns, processes = [], []
    metadata = []
    try:
        for device in devices:
            client, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child, device, model, pages, max_model_len))
            proc.start()
            child.close()
            client.gpu_index, client.worker_pid = device, proc.pid
            conns.append(client)
            processes.append(proc)
        for conn in conns:
            if not conn.poll(300):
                raise TimeoutError("worker initialization timed out")
            metadata.append(receive(conn, "ready"))
        yield conns, metadata
    finally:
        for conn in conns:
            try:
                conn.send(None)
            except (BrokenPipeError, OSError):
                pass
            conn.close()
        for proc in processes:
            proc.join(10)
            if proc.is_alive():
                proc.terminate()
                proc.join()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--devices", type=int, nargs="+", default=[0, 1])
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--pages", type=int, default=16)
    p.add_argument("--interval-ms", type=float, default=110)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--chunk-budget", type=int, help="Enable decode-first mixed prefill with this token budget")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if (len(set(args.devices)) != len(args.devices) or min(args.devices) < 0 or
            args.pages < 3 or min(args.count, args.repeats, args.interval_ms) <= 0):
        p.error("provide distinct GPUs, at least 3 pages and positive run dimensions")
    if args.chunk_budget is not None and not 1 <= args.chunk_budget <= 4096:
        p.error("chunk budget must be between 1 and 4096")
    config = Config(args.model, max_num_batched_tokens=4096, max_model_len=1024,
                    max_num_seqs=16, num_kvcache_blocks=args.pages)
    report = dict(model=Path(args.model).name, pages_per_gpu=args.pages, page_size=PAGE,
                  seed=args.seed, burst=8, interval_ms=args.interval_ms, ttft_slo_ms=250,
                  max_itl_slo_ms=100, workers=[], cases=[])
    with replicas(args.devices, args.model, args.pages) as (conns, metadata):
        report["workers"] = metadata
        for conn in conns:
            replay(traffic(32, 91, True, 1), [conn], config, "guarded", "rr", 250, 100,
                   chunk_budget=args.chunk_budget)
        layouts = [(1, "stock", "rr"), (1, "guarded", "rr")]
        if len(conns) > 1:
            layouts += [(len(conns), "stock", "rr")] + [
                (len(conns), "guarded", mode) for mode in ("rr", "least", "affinity")]
        for mixed in (True, False):
            trace = traffic(args.count, args.seed, mixed, args.interval_ms)
            reference = None
            for rep in range(args.repeats):
                order = layouts if rep % 2 == 0 else layouts[::-1]
                for n, policy, router in order:
                    stats, tokens = replay(trace, conns[:n], config, policy, router, 250, 100,
                                           chunk_budget=args.chunk_budget)
                    if reference is None:
                        reference = tokens
                    stats.update(profile="mixed" if mixed else "unique", trial=rep+1,
                                 trace_sha256=fingerprint(trace),
                                 output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                                 exact_vs_first_stock=sum(a == b for a,b in zip(reference,tokens)))
                    report["cases"].append(stats)
                    print(stats["profile"], rep+1, n, policy, router, round(stats["req_s"],1),
                          stats["slo_met"], flush=True)
        args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
