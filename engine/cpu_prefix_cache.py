"""Replica-local prefix spill on eviction. Worker replies are the publication fence."""

from collections import OrderedDict
from dataclasses import dataclass
from time import perf_counter_ns

from nanovllm.engine.block_manager import BlockManager

from engine.spill_policy import RecentPrefixes
from engine.trial_pages import TrialPages


def worker_exchange(conn, command):
    conn.send(command)
    if not conn.poll(60):
        raise TimeoutError("worker page transfer timed out")
    tag, data = conn.recv()
    if tag != "page_ack":
        raise RuntimeError(f"worker page transfer failed: {data}")
    if command[1] == "reset":
        conn.cpu_cache_active = bool(command[2])
    return data


def reset_cpu_worker(conn):
    if getattr(conn, "cpu_cache_active", False):
        return worker_exchange(conn, ("prefix_pages", "reset", 0))


@dataclass
class HostPage:
    tokens: tuple
    slot: int
    generation: int
    reads: int = 0


class TieredBlocks(BlockManager):
    def __init__(self, num_blocks, block_size, running, capacity, exchange, *,
                 spill_policy="all", spill_window=32, spill_audit=False):
        super().__init__(num_blocks, block_size)
        self.running = running
        if capacity < 1:
            raise ValueError("CPU tier requires at least one page")
        if spill_policy not in ("all", "selective", "trial"):
            raise ValueError("spill_policy must be all, selective or trial")
        self.history = RecentPrefixes(spill_window) if spill_policy != "all" else None
        self.trial = TrialPages(capacity) if spill_policy == "trial" else None
        self.spill_audit = spill_audit
        self.policy_events = []
        self.skipped_keys = {}  # offline diagnostics only, never used for decisions
        self.skipped_policy = self.skipped_ancestor = self.policy_ns = 0
        self.skipped_then_recomputed_pages = 0
        self.exchange = exchange
        self.capacity = capacity
        self.info = exchange(("prefix_pages", "reset", capacity))
        self.cpu = OrderedDict()
        self.next_generation = 0
        self.transferring = set()
        self.protected_keys = set()
        self.transfer_events = []
        self.unused_evicted = self.skipped_protected = self.evicted = 0
        self.current_rid = None
        self.valid = True

    def cpu_lookup(self, h, tokens):
        entry = self.cpu.get(h)
        return self.valid and entry is not None and entry.tokens == tuple(tokens)

    def invalidate(self):
        self.valid = False
        self.cpu.clear()
        self.hash_to_block_id.clear()
        if self.trial:
            self.trial.ancestors.clear()

    def ancestor_available(self, key, displaced_gpu, displaced_cpu):
        if key != displaced_cpu and key in self.cpu:
            return True
        gid = self.hash_to_block_id.get(key)
        return (gid is not None and gid != displaced_gpu and gid not in self.transferring
                and self.blocks[gid].hash == key)

    def prompt_keys(self, seq):
        h = -1
        for i in range((seq.num_prompt_tokens - 1) // self.block_size):
            h = self.compute_hash(seq.block(i), h)
            yield h

    def matches(self, seq):
        if not self.valid:
            raise RuntimeError("worker cache identity was lost; restart the lane")
        h = -1
        hits = []
        for i in range(seq.num_blocks - 1):
            tokens = seq.block(i)
            h = self.compute_hash(tokens, h)
            gid = self.hash_to_block_id.get(h)
            if (gid is not None and gid not in self.transferring
                    and self.blocks[gid].token_ids == tokens):
                hits.append((h, gid))
            elif self.cpu_lookup(h, tokens):
                hits.append((h, None))
            else:
                break
        return hits

    def can_allocate(self, seq):
        matches = self.matches(seq)
        pinned = sum(gid in self.used_block_ids for _, gid in matches)
        reserve = sum(len(s) >= len(s.block_table) * self.block_size for s in self.running)
        return (len(matches) if seq.num_blocks - pinned + reserve <= len(self.free_block_ids)
                else -1)

    def transfer(self, action, entry, h, page):
        self.transferring.add(page)
        start = perf_counter_ns()
        try:
            ack = self.exchange(("prefix_pages", action, self.info["epoch"], entry.slot,
                                 entry.generation, h, page))
            identity = (ack["epoch"], ack["slot"], ack["generation"], ack["page_hash"], ack["page"],
                        ack["bytes"], ack["direction"])
            if identity != (self.info["epoch"], entry.slot, entry.generation, h, page,
                            self.info["page_bytes"], "D2H" if action == "store" else "H2D"):
                raise RuntimeError("page transfer acknowledgement does not match its request")
            self.transfer_events.append(dict(**ack, order=len(self.transfer_events),
                                             rid=self.current_rid, rpc_ms=(perf_counter_ns()-start)/1e6))
        except BaseException:
            # A failed/lost reply may follow a successful write. Never serve old metadata.
            self.invalidate()
            raise
        finally:
            self.transferring.remove(page)

    def trial_event(self, action, key, entry):
        if self.spill_audit:
            self.policy_events.append(dict(action=action, rid=self.current_rid, page_hash=key,
                                           slot=entry.slot, generation=entry.generation,
                                           admitted_count=self.trial.admissions))

    def skip(self, key, reason):
        self.skipped_policy += 1
        self.skipped_ancestor += int(reason in ("ancestor_missing", "trial_ancestor"))
        if self.trial:
            self.trial.skips[reason] += 1
        if self.spill_audit:
            self.skipped_keys[key] = reason
            self.policy_events.append(dict(action="skip", rid=self.current_rid,
                                           page_hash=key, reason=reason))

    def spill(self, block):
        h = block.hash
        if h == -1 or len(block.token_ids) != self.block_size or self.cpu_lookup(h, block.token_ids):
            return
        if h in self.protected_keys:
            self.skipped_protected += 1
            return
        trial_chain = None
        if self.trial:
            start = perf_counter_ns()
            reason, victim, trial_chain = self.trial.plan(
                h, self.history, self.cpu, self.capacity, self.protected_keys)
            self.policy_ns += perf_counter_ns() - start
            if reason != "eligible":
                self.skip(h, reason)
                return
        elif h in self.cpu or len(self.cpu) == self.capacity:
            victim = h if h in self.cpu else next((k for k in self.cpu if k not in self.protected_keys), None)
            if victim is None:
                self.skipped_protected += 1
                return
        else:
            victim = None
        slot = self.cpu[victim].slot if victim is not None else len(self.cpu)
        if self.history is not None and trial_chain is None:
            start = perf_counter_ns()
            keep, reason = self.history.admit(
                h, lambda parent: self.ancestor_available(parent, block.block_id, victim))
            self.policy_ns += perf_counter_ns() - start
            if not keep:
                self.skip(h, reason)
                return
        self.next_generation += 1
        entry = HostPage(tuple(block.token_ids), slot, self.next_generation)
        self.transfer("store", entry, h, block.block_id)
        if victim is not None:
            old = self.cpu.pop(victim)
            if self.trial and victim in self.trial.ancestors:
                del self.trial.ancestors[victim]
                self.trial.unused_evicted += 1
                self.trial_event("trial_evict", victim, old)
            self.evicted += 1
            self.unused_evicted += int(old.reads == 0)
        self.cpu[h] = entry
        if trial_chain is not None:
            self.trial.stored(h, trial_chain)
            self.trial_event("trial_store", h, entry)
        if self.spill_audit:
            self.skipped_keys.pop(h, None)

    def _allocate_block(self):
        page = self.free_block_ids.popleft()
        try:
            assert self.blocks[page].ref_count == 0
            self.spill(self.blocks[page])
        finally:
            self.free_block_ids.appendleft(page)
        return super()._allocate_block()

    def allocate(self, seq, num_cached_blocks):
        assert not seq.block_table
        hits = self.matches(seq)
        if len(hits) != num_cached_blocks:
            raise RuntimeError("page plan changed before allocation")
        self.current_rid = getattr(seq, "rid", seq.seq_id)
        self.protected_keys = {h for h, gid in hits if gid is None}
        acquired = []
        try:
            # Pin all resident matches before any allocation can recycle them, including
            # later GPU hits behind a CPU-only prefix. A free cached page costs one slot.
            for _, gid in hits:
                if gid is not None:
                    block = self.blocks[gid]
                    if block.ref_count == 0:
                        self.free_block_ids.remove(gid)
                        self.used_block_ids.add(gid)
                    block.ref_count += 1
                    acquired.append(gid)
            for i, (h, gid) in enumerate(hits):
                if gid is None:
                    gid = self._allocate_block()
                    acquired.append(gid)
                    entry = self.cpu[h]
                    self.transfer("restore", entry, h, gid)
                    self.blocks[gid].update(h, seq.block(i))
                    self.hash_to_block_id[h] = gid
                    entry.reads += 1
                    if self.trial and h in self.trial.ancestors:
                        del self.trial.ancestors[h]
                        self.trial.promotions += 1
                        self.trial_event("trial_promote", h, entry)
                    self.cpu.move_to_end(h)
                    self.protected_keys.discard(h)
                seq.block_table.append(gid)
            for _ in range(len(hits), seq.num_blocks):
                gid = self._allocate_block()
                acquired.append(gid)
                seq.block_table.append(gid)
            seq.num_cached_tokens = len(hits) * self.block_size
            seq.last_admission_gpu_pages = sum(gid is not None for _, gid in hits)
            seq.last_admission_cpu_pages = len(hits) - seq.last_admission_gpu_pages
            keys = None
            observed = False
            if self.history is not None and getattr(seq, "_spill_observed", None) != self.info["epoch"]:
                start = perf_counter_ns()
                keys = tuple(self.prompt_keys(seq))
                observed = self.history.observe(self.current_rid, keys)
                if self.trial and observed:
                    self.trial.advance()
                seq._spill_observed = self.info["epoch"]
                self.policy_ns += perf_counter_ns() - start
            if self.spill_audit:
                trial_audit = (dict(admitted_count=self.trial.admissions, new_logical_admission=observed)
                               if self.trial else {})
                self.policy_events.append(dict(action="admit", rid=self.current_rid,
                                               prompt_keys=keys if keys is not None else tuple(self.prompt_keys(seq)),
                                               gpu=seq.last_admission_gpu_pages,
                                               cpu=seq.last_admission_cpu_pages, **trial_audit))
        except BaseException:
            seq.block_table[:] = acquired
            self.deallocate(seq)
            raise
        finally:
            self.current_rid = None
            self.protected_keys.clear()

    def may_append(self, seq):
        self.current_rid = getattr(seq, "rid", seq.seq_id)
        try:
            super().may_append(seq)
        finally:
            self.current_rid = None

    def hash_blocks(self, seq):
        super().hash_blocks(seq)
        if self.spill_audit and self.skipped_keys:
            first = seq.num_cached_tokens // self.block_size
            end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
            for gid in seq.block_table[first:end]:
                key = self.blocks[gid].hash
                reason = self.skipped_keys.pop(key, None)
                if reason is not None:
                    self.skipped_then_recomputed_pages += 1
                    self.policy_events.append(dict(action="computed_after_skip",
                                                   rid=getattr(seq, "rid", seq.seq_id),
                                                   page_hash=key, reason=reason))

    def cache_stats(self):
        stores = [e for e in self.transfer_events if e["direction"] == "D2H"]
        restores = [e for e in self.transfer_events if e["direction"] == "H2D"]
        unused_at_end = sum(not e.reads for e in self.cpu.values())
        return dict(**self.info, resident_cpu_pages=len(self.cpu), d2h_pages=len(stores),
                    h2d_pages=len(restores), d2h_bytes=sum(e["bytes"] for e in stores),
                    h2d_bytes=sum(e["bytes"] for e in restores), evicted=self.evicted,
                    unused_stores=self.unused_evicted + unused_at_end,
                    unused_evicted=self.unused_evicted, unused_at_end=unused_at_end,
                    skipped_policy=self.skipped_policy, skipped_ancestor=self.skipped_ancestor,
                    skipped_then_recomputed_tokens=(self.skipped_then_recomputed_pages * self.block_size
                                                    if self.spill_audit else None),
                    policy_ns=self.policy_ns, history_requests=len(self.history.requests) if self.history else 0,
                    peak_history_keys=self.history.peak_keys if self.history else 0,
                    history_mem_bytes=self.history.memory_bytes() if self.history else 0,
                    skipped_protected=self.skipped_protected, valid=self.valid,
                    **(self.trial.stats(self.info["page_bytes"]) if self.trial else {}))


def install_cpu_cache(scheduler, capacity, exchange, *, spill_policy="all", spill_window=32, spill_audit=False):
    """Attach a freshly reset worker tier to an empty scheduler, before adding requests."""
    bm = scheduler.block_manager
    if scheduler.waiting or scheduler.running or bm.used_block_ids or bm.hash_to_block_id:
        raise ValueError("CPU cache installation requires a fresh scheduler")
    scheduler.block_manager = TieredBlocks(len(bm.blocks), bm.block_size,
                                         scheduler.running if scheduler.guarded else (), capacity, exchange,
                                         spill_policy=spill_policy, spill_window=spill_window, spill_audit=spill_audit)
    return scheduler.block_manager
