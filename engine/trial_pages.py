"""Metadata for bounded first-observation spills within a replica's existing CPU pool."""

from collections import Counter, deque


class TrialPages:
    write_limit = 4
    window = 32

    def __init__(self, capacity):
        self.capacity = min(4, capacity)
        self.admissions = 0
        self.write_positions = deque()
        self.ancestors = {}
        self.stores = self.promotions = self.unused_evicted = self.peak = 0
        self.skips = Counter()

    def advance(self):
        self.admissions += 1
        while self.write_positions and self.write_positions[0] <= self.admissions - self.window:
            self.write_positions.popleft()

    def plan(self, key, history, cpu, capacity, protected):
        """Return (reason, victim, ancestors). An empty tuple is a trial root, None is mature."""
        count = history.counts[key]
        if not count:
            return "not_repeated", None, None
        # Same hash with different token IDs was not an existing hit. Keep the
        # old identity, including any descendants that rely on its bytes.
        if key in cpu:
            return "identity_conflict", None, None
        ancestors = None
        if count == 1:
            if len(self.write_positions) >= self.write_limit:
                return "trial_budget", None, None
            chain = []
            parent = history.parents[key]
            while parent is not None:
                if parent not in cpu:
                    return "trial_ancestor", None, None
                chain.append(parent)
                parent = history.parents[parent]
            ancestors = tuple(chain)
        if len(cpu) < capacity and (ancestors is None or len(self.ancestors) < self.capacity):
            return "eligible", None, ancestors
        # Immature candidates may only replace an immature leaf. Keep the CPU
        # chain of every live trial even after its keys age out of history.
        blocked = set(protected)
        for chain in self.ancestors.values():
            blocked.update(chain)
        if ancestors is not None:
            blocked.update(ancestors)
        victim = next((k for k in cpu if k not in blocked and
                       (ancestors is None or k in self.ancestors)), None)
        if victim is None:
            return "trial_capacity", None, None
        return "eligible", victim, ancestors

    def stored(self, key, ancestors):
        self.ancestors[key] = ancestors
        self.write_positions.append(self.admissions)
        self.stores += 1
        self.peak = max(self.peak, len(self.ancestors))

    def stats(self, page_bytes):
        return dict(trial_capacity=self.capacity, trial_window=self.window,
                    trial_write_limit=self.write_limit, trial_observations=self.admissions,
                    trial_stores=self.stores, trial_d2h_bytes=self.stores * page_bytes,
                    trial_promotions=self.promotions, trial_unused_evicted=self.unused_evicted,
                    trial_unused_at_end=len(self.ancestors), trial_peak_resident=self.peak,
                    trial_budget_skips=self.skips["trial_budget"],
                    trial_capacity_skips=self.skips["trial_capacity"],
                    trial_ancestor_skips=self.skips["trial_ancestor"])
