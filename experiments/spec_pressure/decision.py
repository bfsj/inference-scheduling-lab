"""Pure scheduling decisions. No request names, future arrivals or generation budgets."""
from dataclasses import dataclass

CAP = 384
GATED = frozenset(('gate','both'))
ARMS = ('adapt','guard','gate','split','both','block','konly')
BLOCKED = frozenset(('guard','split','both','block'))
ACTUAL = frozenset(('split','both','konly'))

@dataclass(frozen=True)
class Plan:
    pages: int
    usable: int
    free: int
    pressure: bool
    debt: bool
    bypass: bool
    candidate: bool
    cap: int

def visible_pages(requests, size):
    # The working set includes the waiting queue. Count each request's full,
    # currently visible context once, irrespective of current GPU residency.
    # Per-request rounding matters when automatic prefix caching is off.
    if size <= 0:
        raise ValueError(size)
    return sum((r.num_prompt_tokens+r.num_output_tokens+size-1)//size
               for r in requests.values())

def plan(mode, requests, dirty, block_size, total, free, candidate):
    if mode not in (*ARMS,'table'):
        raise ValueError(mode)
    usable = total - 1  # vLLM's null block
    if not 0 <= free <= usable:
        raise ValueError((total, free))
    pages = visible_pages(requests, block_size)
    pressure = pages > usable
    debt = any(i in requests for i in dirty)
    bypass = mode in GATED and (pressure or debt)
    cap = CAP if candidate and mode in BLOCKED and not bypass else 0
    return Plan(pages,usable,free,pressure,debt,bypass,candidate,cap)

def input_work(allocated, requests):
    # Call immediately BEFORE vLLM increments num_computed_tokens.
    return {i:min(n,max(0,requests[i].num_prompt_tokens-requests[i].num_computed_tokens))
            for i,n in allocated.items()}

def limit_width(mode, p, work, requests):
    if p.bypass or not p.candidate:
        return False
    if mode=='guard':
        return True  # exact old behaviour, even when only decoding
    return mode in ACTUAL and any(n and requests[i].num_prompt_tokens>CAP for i,n in work.items())
