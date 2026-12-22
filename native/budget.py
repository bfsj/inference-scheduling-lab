"""Pure scheduling policy. Durations are engine wall milliseconds, not kernel times."""
from bisect import bisect_left
from dataclasses import dataclass
import math
from statistics import median

CALIBRATION = (1, 16, 64, 128, 256, 512, 960)
GRID = (16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 960)
BALANCED = ("shadow", "mixed512", "balanced", "balanced_comm", "stepaware", "stepfit")
WITH_COMM = ("comm", "balanced_comm")
DYNAMIC = ("delay", "comm", *BALANCED)
AR_SITES = 2 * 36  # row-parallel projections only, not an NCCL call counter


def percentile(xs, fraction):
    ordered = sorted(xs)
    return ordered[math.ceil(fraction*len(ordered))-1]


def interpolate(points, n):
    keys = sorted(points)
    pos = bisect_left(keys, n)
    if pos == 0 or pos == len(keys):
        return points[keys[0 if not pos else -1]]
    lo, hi = keys[pos-1:pos+1]
    return points[lo] + (points[hi]-points[lo])*(n-lo)/(hi-lo)


def fit(rows, repetitions, communication=None):
    """Fit before scoring, only from isolated, uncached first steps.

    Full-step timing already includes TP communication. Add only the *excess*
    of upper-quartile AR cost over its median. This is a conservative risk
    model, not a decomposition of the model's actual device critical path.
    """
    durations = {n: [] for n in CALIBRATION}
    for r in rows:
        if r["case"] != "profile" or r["kind"] != "step":
            continue
        n = r["tokens"]
        if n not in durations or len(r["work"]) != 1 or r["pending"]:
            raise ValueError(f"unexpected calibration batch: {r}")
        durations[n].append(r["total_ms"])
    envelope = {}
    previous = 0
    for n, xs in durations.items():
        if len(xs) != repetitions or not all(math.isfinite(x) and x > 0 for x in xs):
            raise ValueError(f"bad calibration data {n} {xs}")
        previous = max(previous, percentile(xs,.75))
        envelope[n] = previous
    tail = {}
    if communication:
        for n, item in communication["all_reduce"].items():
            times = item["event_us"]["rounds"]
            if len(times) < 4 or not all(0 < x < 1e7 for x in times):
                raise ValueError("bad AllReduce data")
            tail[int(n)] = AR_SITES*max(0, percentile(times,.75)-median(times))/1000
        if min(tail) > 1 or max(tail) < max(GRID):
            raise ValueError("missing communication sizes")
    return dict(samples=durations, envelope_ms=envelope, ar_tail_ms=tail)


@dataclass(frozen=True)
class Choice:
    cap: int
    gap_left_ms: float
    window_ms: float
    expected_ms: float
    ar_margin_ms: float
    floor: int
    reason: str


@dataclass(frozen=True)
class StepChoice(Choice):
    fit_cap: int  # ceiling the old dynamic rule would use in this state


class Budget:
    def __init__(self, profile, mode):
        if mode not in DYNAMIC:
            raise ValueError(mode)
        self.base = {int(k):v for k,v in profile["envelope_ms"].items()}
        if set(self.base) != set(CALIBRATION) or not all(
                math.isfinite(v) and v > 0 for v in self.base.values()):
            raise ValueError("incomplete timing profile")
        self.balanced = mode in BALANCED
        self.fixed_mixed = mode == "mixed512"
        self.stepaware = mode in ("stepaware","stepfit")
        self.exact_finish = mode == "stepfit"
        self.tail = {int(k):v for k,v in profile["ar_tail_ms"].items()} if mode in WITH_COMM else {}
        if mode in WITH_COMM and not self.tail:
            raise ValueError("comm arm requires paired NCCL data")
        self.costs = {}

    def estimate(self, n):
        if n not in self.costs:
            t = interpolate(self.base,n)
            ar = min(.5*t, max(0.,interpolate(self.tail,n))) if self.tail else 0.
            self.costs[n] = t+ar, ar
        return self.costs[n]

    def choose(self, ceiling, decodes, oldest_gap_ms, oldest_wait_ms, pending_ms,
               covered=False, *, remaining=None):
        if not 0 <= decodes <= ceiling:
            raise ValueError("cannot protect decode within the step limit")
        left = 100.-oldest_gap_ms-pending_ms-10.  # reserve transport and prediction slack
        window = max(0., min(25., left*.5))
        if self.balanced:
            # A pending batch expected to emit for *every* live stream
            # starts the next gap. A missed deadline on that pending batch
            # cannot be recovered by withholding work from the next one.
            if covered:
                left = 90.
            # Limit incremental work above a calibrated small step. A
            # fixed absolute 25 ms ceiling can be below even a single decode.
            base = interpolate(self.base, max(1,decodes))
            window = max(0.,min(left, base+min(16.,.5*(left-base))))
        top = min(ceiling, max(decodes, max(GRID)))
        floor = 0
        if not decodes:
            # With no ongoing stream, the earliest first token takes priority.
            cap, reason = top, "first"
        elif oldest_wait_ms is None:
            cap, reason = decodes, "decode"
        else:
            if self.fixed_mixed:
                # Same queue order, timing instrumentation and progress floors as
                # balanced. 512 includes the already decoding tokens.
                cap, reason = min(top, max(512, decodes)), "mixed512"
            else:
                cap, reason = decodes, "protect"
                for n in GRID:
                    if decodes < n <= top and self.estimate(n)[0] <= window:
                        cap, reason = n, "fit"
            # FCFS still picks requests. These are progress floors, not a TTFT guarantee.
            # The clock also covers already-admitted partial prefill requests.
            floor = 64 if oldest_wait_ms >= 200 else 16 if oldest_wait_ms >= 125 else 0
            lower = min(top,decodes+floor)
            if lower > cap:
                cap, reason = lower, "aged"
        if self.stepaware:
            fit_cap = cap
            if decodes and oldest_wait_ms is not None:
                # Only buy extra work if it will turn the front request's
                # partial prefill into its final prefill. Earlier chunks and
                # KV hits have already been subtracted by the scheduler.
                if remaining is not None and remaining < 1:
                    raise ValueError("invalid prefill remainder")
                base_cap = min(fit_cap, max(512, lower))
                needed = decodes + remaining if remaining is not None else 0
                # The earlier grid can reject 768 although 560 would fit.
                # Check the actual finish point, without extending the clock
                # window. If even 512 does not fit, preserve the old guard.
                if self.exact_finish:
                    fits = (base_cap == 512 and 512 < needed <= top and
                            self.estimate(needed)[0] <= window)
                else:
                    fits = base_cap < needed <= fit_cap
                if fits:
                    cap, reason = needed, "finish"
                elif base_cap < fit_cap:
                    cap, reason = base_cap, "no_step_saved"
            expected, extra = self.estimate(cap)
            return StepChoice(cap, left, window, expected, extra, floor, reason, fit_cap)
        expected, extra = self.estimate(cap)
        return Choice(cap, left, window, expected, extra, floor, reason)
