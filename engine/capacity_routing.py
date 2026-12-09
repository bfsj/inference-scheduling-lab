"""Read-only admission estimates for independent, fixed-version nano-vLLM replicas."""

from dataclasses import asdict, dataclass

from nanovllm.engine.block_manager import BlockManager


def prefix_keys(tokens, size):
    """The final block always supplies logits, even when it is a full block."""
    previous = -1
    for offset in range(0, ((len(tokens) - 1) // size) * size, size):
        page = list(tokens[offset:offset + size])
        previous = BlockManager.compute_hash(page, previous)
        yield previous, page


@dataclass(frozen=True)
class Estimate:
    gpu_pinned_hits: int
    gpu_reclaimable_hits: int
    cpu_hits: int
    unavailable_pages: int
    free_pages: int
    decode_reserve: int
    queue_pages: int
    needed_free_pages: int
    prefill_tokens: int
    queue_work: int

    @property
    def fits(self):
        return self.needed_free_pages + self.decode_reserve + self.queue_pages <= self.free_pages

    @property
    def score(self):
        return self.prefill_tokens + self.queue_work

    def record(self):
        return {**asdict(self), "fits": self.fits, "score": self.score}


def _hits(manager, keys, blocked):
    pinned = reclaimable = cpu = 0
    cpu_lookup = getattr(manager, "cpu_lookup", None)
    for key, tokens in keys:
        page = manager.hash_to_block_id.get(key)
        if (page is not None and page not in blocked and
                manager.blocks[page].token_ids == tokens):
            if page in manager.used_block_ids:
                pinned += 1
            else:
                reclaimable += 1
        elif cpu_lookup is not None and cpu_lookup(key, tokens):
            cpu += 1
        else:
            break
    return pinned, reclaimable, cpu


def estimate(scheduler, keys, length):
    bm = scheduler.block_manager
    size = bm.block_size
    blocked = set(getattr(bm, "transferring", ()))
    for seq in (*scheduler.waiting, *scheduler.running):
        if seq.num_scheduled_tokens:
            first = seq.num_cached_tokens // size
            last = (seq.num_cached_tokens + seq.num_scheduled_tokens + size - 1) // size
            blocked.update(seq.block_table[first:last])
    pinned, reclaimable, cpu = _hits(bm, keys, blocked)
    free = len(bm.free_block_ids) - len(blocked.intersection(bm.free_block_ids))
    reserve = sum(len(seq) >= len(seq.block_table) * size for seq in scheduler.running)
    outstanding = queued_pages = 0
    for seq in (*scheduler.waiting, *scheduler.running):
        cached_tokens = seq.num_cached_tokens
        if not seq.block_table:
            # A waiting ingress already has a lane but has not pinned its pages.
            # Give it first claim. Idle cached pages still occupy free slots at admission.
            ref, idle, host = _hits(bm, prefix_keys(seq.token_ids, size), blocked)
            queued_pages += seq.num_blocks - ref
            cached_tokens = (ref + idle + host) * size
        outstanding += max(0, len(seq) - cached_tokens)
        outstanding += 16 * min(24, max(0, seq.max_tokens - seq.num_completion_tokens))
    return Estimate(pinned, reclaimable, cpu, len(blocked), free, reserve, queued_pages,
                    (length + size - 1) // size - pinned,
                    length - size * (pinned + reclaimable + cpu), outstanding)


def capacity_decision(rid, loads, schedulers, prompt):
    size = schedulers[0].block_manager.block_size
    keys = tuple(prefix_keys(prompt, size))
    estimates = [estimate(s, keys, len(prompt)) for s in schedulers]
    options = [i for i, e in enumerate(estimates) if e.fits]
    lane = min(options, key=lambda i: (estimates[i].score, loads[i], (i-rid) % len(loads)),
               default=None)
    return {"lane": lane, "candidates": [e.record() for e in estimates]}
