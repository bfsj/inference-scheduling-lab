"""Locate coincident slow requests on the client's monotonic clock, one rate per run.

Example (from the repository root):
  python -m checks.check_http_tail_overlap results/http-slo-capacity --rate 2

CSV includes one row per unsuccessful or SLO-missing request of each valid
formal trio. Sources, local request IDs and the receiving token's ordinal
(first token = 1) identify the exact events in client.json. Overlap records
use times in ms relative to the first planned arrival of this case only.
"""
import argparse
import csv
import sys
from pathlib import Path

if __package__:
    from .check_http_slo import read
else:
    from check_http_slo import read


FIELDS = ("case", "round", "arm", "request", "cohort", "duration_class",
          "planned_ms", "sent_ms", "response_headers_ms", "first_token_ms",
          "ttft_ms", "max_gap_ms", "slow_gaps", "peer_gaps_during_first_wait",
          "peer_gaps_during_slow_gaps")


def interval_label(rid, token, start, end):
    return f"{rid}/{token}@{start:.3f}..{end:.3f}"


def intersecting(gaps, rid, start, end):
    """Intervals have positive overlap, not merely endpoints that touch."""
    return [interval_label(peer, token, max(start, a), min(end, b))
            for peer, token, a, b in gaps
            if peer != rid and max(start, a) < min(end, b)]


def misses(client, source, ttft_limit, gap_limit):
    slow_gaps = []
    for row in client["rows"]:
        ts = row["token_times_ms"]
        for token, (a, b) in enumerate(zip(ts, ts[1:]), 2):
            if b - a > gap_limit:
                slow_gaps.append((row["id"], token, a, b))

    for row in client["rows"]:
        rid, ts = row["id"], row["token_times_ms"]
        planned, sent = row["planned_ms"], row["sent_ms"]
        first = ts[0] if ts else None
        ttft = first - planned if ts else None
        own = [g for g in slow_gaps if g[0] == rid]
        if row["outcome"] != "done":
            cause = row["outcome"]
        elif ttft > ttft_limit:
            cause = "both" if own else "ttft_only"
        elif own:
            cause = "gap_only"
        else:
            continue
        # Start at the actual HTTP send. A late client dispatch does not count
        # as the request waiting for service, even though it counts toward TTFT.
        wait_overlaps = (intersecting(slow_gaps, rid, sent, first)
                         if sent is not None and ts else [])
        gap_overlaps = [f"{t}:{detail}" for _, t, a, b in own
                        for detail in intersecting(slow_gaps, rid, a, b)]
        longest = max((b - a for a, b in zip(ts, ts[1:])), default=None)
        timings = [planned, sent, row["headers_ms"], first, ttft, longest]
        yield [source, client["round"], client["arm"], rid, row["cohort"], cause,
               *(round(x, 3) if x is not None else "" for x in timings),
               "|".join(interval_label(*g) for g in own), "|".join(wait_overlaps),
               "|".join(gap_overlaps)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--output", type=Path, help="default: stdout")
    args = parser.parse_args()
    protocol = read(args.directory / "protocol.json")
    trials = [t for t in read(args.directory / "grid.json")
              if t["valid"] and t["phase"] != "pilot" and t["rate"] == args.rate]
    if sorted(t["round"] for t in trials) != [1, 2, 3]:
        parser.error("three valid formal trios must be archived at the specified rate")
    rows = []
    for trial in trials:
        for arm in ("A", "B", "C"):
            entry = trial["arms"][arm]
            source = entry["folder"] + "/client.json"
            client = read(args.directory / source)
            missing = list(misses(client, source, protocol["ttft_limit_ms"], protocol["max_gap_limit_ms"]))
            if len(missing) + entry["met"] != len(client["rows"]):
                raise ValueError(f"{source}: classifications disagree with the recorded pass count")
            rows.extend(missing)
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerows([FIELDS, *rows])
    else:
        csv.writer(sys.stdout, lineterminator="\n").writerows([FIELDS, *rows])


if __name__ == "__main__":
    main()
