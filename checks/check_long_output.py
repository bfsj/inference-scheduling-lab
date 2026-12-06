"""Audit long-output HTTP/SSE interference against fixed, same-ID short-request comparisons."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median

from checks.check_http_slo import as_csv, band, case_integrity, check_environment, check_journal
from checks.check_http_slo import measure, p95, read, require


ARMS = ("A", "B")
ROUNDS = (1, 2, 3)
LONG_IDS = (0, 5, 10, 14, 17, 20, 27, 31, 34, 38, 41, 46, 48, 53, 58, 60)
ANCHORS = tuple(i+1 for i in LONG_IDS)
GROUPS = ("successors", "all_later_short")
OVERLAPS = ("all", "A_any", "B_any", "common", "same_long", "both_direct", "A_only", "B_only", "neither")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_traces(root, prior, trace, p):
    old = read(prior / "trace.json")
    require(tuple(p["long_ids"]) == LONG_IDS and p["short_max_tokens"] == 8 and
            p["long_max_tokens"] == 128 and p["count"] == 64 and list(p["rates"]) == [2, 8, 48],
            "predefined long IDs, output limits or rate grid")
    require(tuple(p["successor_ids"]) == ANCHORS and p["original_trace_sha256"] == fingerprint(prior/"trace.json")
            and p["min_common_overlap"] == 8 and p["followup_rate"] == 16 and
            p["coverage_trigger_rates"] == [8,48], "frozen anchor identity or follow-up rule")
    require(trace["warmup"] == old["warmup"] and len(trace["requests"]) == len(old["requests"]) == 64,
            "changed warmup or request sequence")
    require(trace["tokenizer_sha256"] == old["tokenizer_sha256"], "changed tokenizer")
    for i, (a, b) in enumerate(zip(trace["requests"], old["requests"])):
        maximum = 128 if i in LONG_IDS else 8
        require(a["id"] == b["id"] == i and a["max_tokens"] == maximum and b["max_tokens"] == 8 and
                all(a[k] == b[k] for k in ("token_ids", "prompt", "input_sha256", "cohort",
                                             "previous_prompt_prefix_pages")) and
                len(a["token_ids"])+maximum <= p["context_limit"], f"altered prompt, ID or budget: {i}")
        payload = json.dumps(a["token_ids"], separators=(",", ":")).encode("ascii")
        require(hashlib.sha256(payload).hexdigest() == a["input_sha256"], f"token digest: {i}")
    for long_id, anchor in zip(LONG_IDS, ANCHORS):
        require(anchor < len(old["requests"]) and anchor not in LONG_IDS and long_id < anchor,
                "successor must be the short request immediately after each long ID")


def long_state(rows, limit_ms):
    per_request = {}
    for rid in LONG_IDS:
        row = rows[rid]
        times = row["token_times_ms"]
        gaps = [b-a for a,b in zip(times,times[1:])]
        largest = max(gaps, default=None)
        per_request[rid] = dict(id=rid, outcome=row["outcome"], reason=row["reason"], budget=row["max_tokens"],
                                actual_tokens=len(times), first_ms=times[0] if times else None,
                                last_ms=times[-1] if times else None, max_gap_ms=largest,
                                over_limit=None if largest is None else largest > limit_ms)
    return per_request


def active_at(planned, long_rows):
    # Both ends are observed client SSE frames. The comparison uses scheduled arrival, before dispatch.
    return {i for i,r in long_rows.items() if r["actual_tokens"] >= 2 and r["first_ms"] < planned < r["last_ms"]}


def cohort_metrics(rows, mask, ttl, gap_limit):
    counts = Counter()
    firsts, worst_gaps = [], []
    for i in mask:
        row = rows[i]
        counts[row["outcome"]] += 1
        if row["outcome"] != "done":
            continue
        times = row["token_times_ms"]
        first = times[0] - row["planned_ms"]
        firsts.append(first)
        gaps = [b-a for a,b in zip(times, times[1:])]
        if gaps:
            worst_gaps.append(max(gaps))
        late, stall = first > ttl, max(gaps, default=0.) > gap_limit
        kind = ("both_miss" if late and stall else "ttft_only_miss" if late
                else "gap_only_miss" if stall else "met")
        counts[kind] += 1
        counts["tokens"] += len(times)
        counts["eos"] += row["reason"] == "eos"
    result = {k:counts[k] for k in ("done","rejected","timeout","error","met","gap_only_miss",
                                     "ttft_only_miss","both_miss","tokens","eos")}
    exceeded = sum(v > gap_limit for v in worst_gaps)
    return dict(offered=len(mask), **result, ttft_p95_ms=p95(firsts), gap_observed=len(worst_gaps),
                max_gap_p95_ms=p95(worst_gaps), over_gap=exceeded,
                over_gap_fraction=exceeded/len(worst_gaps) if worst_gaps else None)


def id_list(values):
    return " ".join(str(i) for i in sorted(values))


def difference(b, a):
    return b-a if a is not None and b is not None else None


def pair_stats(window, rate, trial, arms, gap_limit):
    streams = {a:long_state(arms[a]["rows"], gap_limit) for a in ARMS}
    pairs, aggregates = [], []
    for i, (a,b) in enumerate(zip(arms["A"]["rows"], arms["B"]["rows"])):
        if i in LONG_IDS or i <= LONG_IDS[0]:
            continue
        require(a["id"] == b["id"] == i and a["planned_ms"] == b["planned_ms"], "unpaired request")
        at = a["planned_ms"]
        busy_a, busy_b = (active_at(at, streams[x]) for x in ARMS)
        state = ("common" if busy_a and busy_b else "A_only" if busy_a
                 else "B_only" if busy_b else "neither")
        tt_a, tt_b = (r["token_times_ms"][0] - at if r["outcome"] == "done" else None for r in (a,b))
        pairs.append(dict(window=window,rate=rate,round=trial,id=i,successor_of=i-1 if i in ANCHORS else None,
                          overlap=state,same_long_ids=id_list(busy_a & busy_b),A_active_ids=id_list(busy_a),
                          B_active_ids=id_list(busy_b),A_direct=i in ANCHORS and i-1 in busy_a,
                          B_direct=i in ANCHORS and i-1 in busy_b,
                          planned_ms=at,A_outcome=a["outcome"],B_outcome=b["outcome"],
                          A_ttft_ms=tt_a,B_ttft_ms=tt_b,B_minus_A_ms=difference(tt_b,tt_a)))
    for group in GROUPS:
        candidates = [r for r in pairs if group == "all_later_short" or r["successor_of"] is not None]
        for overlap in OVERLAPS:
            if group != "successors" and overlap == "both_direct":
                continue
            selected = [r for r in candidates if overlap == "all" or overlap == r["overlap"]
                        or (overlap == "same_long" and r["same_long_ids"])
                        or (overlap == "both_direct" and r["A_direct"] and r["B_direct"])
                        or (overlap == "A_any" and r["A_active_ids"])
                        or (overlap == "B_any" and r["B_active_ids"])]
            matched = [r for r in selected if r["B_minus_A_ms"] is not None]
            ta, tb = (p95([r[a+"_ttft_ms"] for r in matched]) for a in ARMS)
            deltas = [r["B_minus_A_ms"] for r in matched]
            aggregates.append(dict(window=window,rate=rate,round=trial,group=group,overlap=overlap,
                                   count=len(selected),matched_done=len(matched),ids=id_list(r["id"] for r in selected),
                                   A_ttft_p95_ms=ta,B_ttft_p95_ms=tb,B_minus_A_p95_ms=difference(tb,ta),
                                   B_minus_A_per_id_median_ms=median(deltas) if deltas else None,
                                   B_minus_A_per_id_p95_ms=p95(deltas)))
    return streams, pairs, aggregates


def summarize(groups):
    result = {}
    for key, rows in groups.items():
        require(len({r["round"] for r in rows}) == len(rows), f"duplicate round for {key}")
        by_round = {r["round"]:r for r in rows}
        node = result
        for part in key:
            node = node.setdefault(str(part), {})
        keys = ("count", "matched_done", "A_ttft_p95_ms", "B_ttft_p95_ms", "B_minus_A_p95_ms",
                "B_minus_A_per_id_median_ms")
        for metric in keys:
            node[metric] = band([by_round[t][metric] if t in by_round else None for t in ROUNDS])
    return result


def audit_window(root, prior, window, rates, partial):
    p = read(root / "protocol.json")
    trace = read(root / "trace.json")
    env = read(root / "environment.json")
    digest = fingerprint(root / "trace.json")
    if window == "long128":
        verify_traces(root, prior, trace, p)
        check_environment(root, digest, p, partial=partial)
        previous = read(prior / "environment.json")
        for k in ("device_uuid", "nano_sha256", "packages", "model", "sqlite"):
            require(env[k] == previous[k], f"changed historical comparison setting: {k}")
        require((root / "model.sha256").read_text().splitlines() ==
                (prior / "model.sha256").read_text().splitlines(), "changed historical weights")
    target = dict(ttft_ms=p["ttft_limit_ms"], gap_ms=p["max_gap_limit_ms"], lag_clock="send",
                  required_fraction=p["min_slo_fraction"], lag_p95_ms=p["max_sent_lag_p95_ms"],
                  lag_max_ms=p["max_sent_lag_ms"])
    grid = read(root / "grid.json")
    attempts = {}
    selected = {}
    all_rounds, anchor_trials, long_streams, short_pairs = [], [], [], []
    visited = []
    for group in grid:
        rate, trial, attempt = (group[k] for k in ("rate", "round", "attempt"))
        if group["phase"] == "pilot" or rate not in rates:
            continue
        order = group["order"]
        if window == "long128":
            expected_phase = "overlap_followup" if rate == 16 else "mixed_length"
            expected_order = list(p["order_by_rate"][str(int(rate))][trial-1])
            require(group["phase"] == expected_phase and order == expected_order and set(order) == set(ARMS),
                    "phase or arm rotation")
        key = (rate, trial)
        require(trial in ROUNDS and attempt == attempts.get(key, 0)+1 and attempt <= 2 and key not in selected,
                "unexpected duplicate or missing pair attempt")
        attempts[key] = attempt
        metrics = {}
        clients = {}
        rows = []
        for arm in order:
            if arm not in ARMS:
                continue
            runtime = group["arms"][arm]
            folder = root / runtime["folder"]
            if partial and not (folder / "case.json").is_file():
                break
            meta, client = read(folder / "case.json"), read(folder / "client.json")
            require((meta["phase"],meta["rate"],meta["round"],meta["arm"],meta["attempt"]) ==
                    (group["phase"],rate,trial,arm,attempt) and
                    (client["arm"],client["round"],client["rate"]) == (arm,trial,rate) and
                    client["count"] == len(trace["requests"]) == 64 and client["trace_sha256"] == digest and
                    meta["worker_pid"] == env["worker"]["worker_pid"], "case identity, worker or trace")
            case_integrity(meta, client, trace, p)
            check_journal(folder, client)
            stats = measure(client, trace["requests"], target)
            require((stats["met"],stats["offered"],stats["slo_pass"],stats["client_valid"]) ==
                    (runtime["met"],runtime["arrivals"],runtime["passed"],runtime["client_valid"]),
                    "runtime classification differs from client timestamps")
            stats.update(window=window,phase=group["phase"],rate=rate,round=trial,arm=arm,attempt=attempt,
                         path=runtime["folder"])
            for name, subset in (("marked_long",LONG_IDS),("short",sorted(set(range(64))-set(LONG_IDS)))):
                cohort = cohort_metrics(client["rows"],subset,target["ttft_ms"],target["gap_ms"])
                stats.update({name+"_"+k:v for k,v in cohort.items()})
            if window == "long128":
                visited.append((runtime["folder"],meta["start_unix_ns"],meta["end_unix_ns"]))
            metrics[arm], clients[arm] = stats, client
            rows.append(stats)
        if len(clients) != 2:
            require(partial, "unpaired case")
            continue
        valid = all(s["client_valid"] for s in metrics.values())
        if window == "short8":
            # Match the parent study's entire A/B/C validity unit, including C's sender clock.
            valid = valid and group["arms"]["C"]["client_valid"]
        require(valid == group["valid"], "grid sender-validity mismatch")
        if window == "long128":
            observed = {}
            for a in ARMS:
                timeline = long_state(clients[a]["rows"],target["gap_ms"])
                observed[a] = {str(i):sorted(active_at(clients[a]["rows"][i]["planned_ms"],timeline))
                               for i in ANCHORS}
            common = [i for i in ANCHORS if all(observed[a][str(i)] for a in ARMS)]
            require(group["common_overlap_ids"] == common and group["overlap_long_stream_ids"] == observed,
                    "runtime overlap IDs differ from independent SSE event scan")
        for row in rows:
            row["selected"] = valid
        all_rounds.extend(rows)
        if not valid:
            continue
        selected[key] = True
        streams, pairs, aggregates = pair_stats(window, rate, trial, clients, target["gap_ms"])
        for arm, entries in streams.items():
            long_streams.extend(dict(window=window,rate=rate,round=trial,arm=arm,**v)
                                for v in entries.values())
        short_pairs.extend(pairs)
        anchor_trials.extend(aggregates)
    if window == "long128" and not partial:
        require(all(a[2] <= b[1] for a,b in zip(visited,visited[1:])), "cases not run in declared order")
        paths = {p.parent.relative_to(root).as_posix() for p in root.glob("rounds/*/case.json")}
        require({n for n,_,_ in visited} == paths and len(visited)==len(paths), "omitted or duplicate cases")
    if not partial:
        for rate in rates:
            for trial in ROUNDS:
                require((rate,trial) in selected or attempts.get((rate,trial)) == 2, "missing complete pair/retry")
    return all_rounds, long_streams, short_pairs, anchor_trials


def check(root, prior, partial=False):
    plan = read(root / "protocol.json")
    grid = read(root / "grid.json")
    measured = {g["rate"] for g in grid}
    rates = list(plan["rates"])
    if 16 in measured:
        rates.append(16)
    datasets = [audit_window(f,prior,w,rates,partial) for f,w in ((root,"long128"),(prior,"short8"))]
    rounds, longs, short, pairs = [sum((d[i] for d in datasets),[]) for i in range(4)]
    distributions = defaultdict(list)
    for r in pairs:
        distributions[r["window"],r["rate"],r["group"],r["overlap"]].append(r)
    if not partial:
        main_covered = False
        for rate in (8,48):
            joint = distributions["long128",rate,"successors","common"]
            if len(joint) == 3 and all(r["count"] >= 8 for r in joint):
                main_covered = True
        expected = plan["rates"] if main_covered else [*plan["rates"],16]
        require(sorted(measured) == sorted(expected), "overlap-only follow-up rule")
        require(list(dict.fromkeys(g["rate"] for g in grid)) == expected, "rate sweep order")
        coverage = {}
        for rate in plan["rates"]:
            by_round = {r["round"]:r["count"] for r in distributions["long128",rate,"successors","common"]}
            coverage[str(rate)] = [by_round.get(i) for i in ROUNDS]
        require(read(root/"coverage-decision.json") == dict(coverage=coverage,run_followup=not main_covered),
                "runtime coverage trigger differs from frozen rule")
    effects, arm_series, historical = [], [], []
    cells = {(r["window"],r["rate"],r["round"],r["arm"]):r for r in rounds if r["selected"]}
    for window in ("long128","short8"):
        for rate in rates:
            row = dict(window=window,rate=rate)
            for arm in ARMS:
                observed = [cells.get((window,rate,t,arm)) for t in ROUNDS]
                keys = ("met","met_fraction","goodput_req_s","marked_long_max_gap_p95_ms",
                        "marked_long_over_gap","marked_long_over_gap_fraction","marked_long_tokens",
                        "marked_long_eos","short_ttft_p95_ms","short_ttft_only_miss","short_both_miss")
                arm_series.append(dict(window=window,rate=rate,arm=arm,
                                       **{k:band([r[k] if r else None for r in observed]) for k in keys}))
            for metric in ("marked_long_max_gap_p95_ms","marked_long_over_gap_fraction","short_ttft_p95_ms",
                           "ttft_p95_ms","itl_p95_ms","goodput_req_s","met_fraction"):
                vals = []
                for rnd in ROUNDS:
                    a,b = (cells.get((window,rate,rnd,x)) for x in ARMS)
                    vals.append(difference(b[metric],a[metric]) if a and b else None)
                row[metric] = band(vals)
            effects.append(row)
    for rate in rates:
        for arm in ARMS:
            new = [cells.get(("long128",rate,t,arm)) for t in ROUNDS]
            old = [cells.get(("short8",rate,t,arm)) for t in ROUNDS]
            keys = ("met","goodput_req_s","marked_long_max_gap_p95_ms","marked_long_over_gap_fraction",
                    "short_ttft_p95_ms")
            historical.append(dict(rate=rate,arm=arm,**{k:band([difference(n[k],o[k]) if n and o else None
                              for n,o in zip(new,old)]) for k in keys}))
    return dict(registered_long_ids=LONG_IDS,registered_successors=ANCHORS,observed_rates=rates,
                nearest_rank=True,per_arm=arm_series,paired_B_minus_A=effects,
                separate_window_long128_minus_short8=historical,short_request_groups=summarize(distributions)), {
        "rounds.csv":rounds, "long-streams.csv":longs, "short-pairs.csv":short, "pair-summary.csv":pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--prior",type=Path,help="original eight-token study; default sibling http-slo-capacity")
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--partial",action="store_true")
    args = parser.parse_args()
    prev = args.prior or args.directory.parent / "http-slo-capacity"
    result, tables = check(args.directory,prev,args.partial)
    if args.partial:
        require(not args.write, "partial data cannot overwrite an archive")
        print(json.dumps(result["paired_B_minus_A"],indent=2))
        return
    outputs = {"summary.json":json.dumps(result,indent=2,allow_nan=False)+"\n"}
    outputs.update({name:as_csv(records,list(records[0])) for name,records in tables.items()})
    for name,content in outputs.items():
        file = args.directory / name
        if args.write:
            file.write_text(content,encoding="utf8",newline="")
        else:
            require(file.read_text(encoding="utf8") == content, f"stale {name}")
    print(f"Verified {len(tables['rounds.csv'])} raw cases including historical A/B controls, "
          f"{len(tables['short-pairs.csv'])} same-ID short request pairs")


if __name__ == "__main__":
    main()
