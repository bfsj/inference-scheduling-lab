"""Online two-observation admission over a bounded window of logical requests."""

from collections import Counter, OrderedDict
from sys import getsizeof


class RecentPrefixes:
    def __init__(self, window=32):
        if window < 2:
            raise ValueError("spill window must hold at least two requests")
        self.window = window
        self.requests = OrderedDict()
        self.counts = Counter()
        self.parents = {}
        self.peak_keys = 0

    def observe(self, rid, keys):
        """Record all reusable full prompt pages, including previously uncached ones."""
        if rid in self.requests:
            return False
        if len(self.requests) == self.window:
            _, expired = self.requests.popitem(last=False)
            for key in expired:
                self.counts[key] -= 1
                if not self.counts[key]:
                    del self.counts[key], self.parents[key]
        keys = tuple(keys)
        self.requests[rid] = keys
        parent = None
        for key in keys:
            if key in self.parents and self.parents[key] != parent:
                raise ValueError("prefix keys must encode their ancestry")
            self.parents[key] = parent
            self.counts[key] += 1
            parent = key
        self.peak_keys = max(self.peak_keys, len(self.counts))
        return True

    def admit(self, key, available):
        """Check ancestors against the resident set after the planned replacement."""
        if self.counts[key] < 2:
            return False, "not_repeated"
        parent = self.parents[key]
        while parent is not None:
            if not available(parent):
                return False, "ancestor_missing"
            parent = self.parents[parent]
        return True, "eligible"

    def memory_bytes(self):
        """CPython object footprint at sampling time, counting shared objects once."""
        seen = set()

        def size(obj):
            if id(obj) in seen:
                return 0
            seen.add(id(obj))
            total = getsizeof(obj)
            if isinstance(obj, dict):
                total += sum(size(k) + size(v) for k, v in obj.items())
            elif isinstance(obj, tuple):
                total += sum(size(k) for k in obj)
            return total

        return getsizeof(self) + size(vars(self))
