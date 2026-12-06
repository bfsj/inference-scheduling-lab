"""Recompute an open-loop HTTP/SSE capacity sweep from client event timestamps."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing, ExitStack
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sqlite3
from statistics import median
import tarfile
from tempfile import TemporaryDirectory


ARMS = ("A", "B", "C")
TRIALS = (1, 2, 3)
COUNTS = ("offered", "done", "rejected", "timeout", "error", "met")
MISSES = ("ttft_only_miss", "gap_only_miss", "both_miss")
TIMINGS = ("ttft_p95_ms", "itl_p95_ms", "max_gap_per_request_p95_ms",
           "end_to_end_p95_ms", "dispatch_lag_p95_ms", "dispatch_lag_max_ms",
           "send_lag_p95_ms", "send_lag_max_ms")
METRICS = (*COUNTS, *MISSES, "tokens", "met_fraction", "goodput_req_s", "wall_s", *TIMINGS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    if not path.is_file() and path.with_suffix(path.suffix + ".gz").is_file():
        path = path.with_suffix(path.suffix + ".gz")
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_bytes())


def p95(values):
    if not values:
        return None
    return sorted(values)[math.ceil(len(values) * .95) - 1]


def band(values):
    present = [v for v in values if v is not None]
    return {"rounds": values, "median": median(present) if present else None,
            "min": min(present, default=None), "max": max(present, default=None)}


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def check_trace(trace, protocol):
    require(len(trace["requests"]) == protocol["count"] and len(trace["warmup"]) == 4,
            "frozen workload size")
    require(trace["page_tokens"] == protocol["page_tokens"], "trace page size")
    prefixes = []
    for entries in (trace["warmup"], trace["requests"]):
        seen = set()
        for i, item in enumerate(entries):
            ids = item["token_ids"]
            digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()
            blocks = [tuple(ids[:end]) for end in range(protocol["page_tokens"], len(ids), protocol["page_tokens"])]
            require(item["id"] == i and len(ids) > 0 and item["input_sha256"] == digest and
                    item["max_tokens"] == protocol["output_limit"] and
                    len(ids) + item["max_tokens"] <= protocol["context_limit"] and
                    item["previous_prompt_prefix_pages"] == sum(k in seen for k in blocks),
                    f"frozen request {i} fingerprint, length or shared prefix")
            seen.update(blocks)
        prefixes.append(seen)
    require(prefixes[0].isdisjoint(prefixes[1]), "warmup shares a full prefix with the measured load")


def idle(state, pages):
    return (state["healthy"] and state["active"] == state["ingress_waiting"] == 0 and
            len(state["replicas"]) == 1 and all(x["healthy"] and x["pinned"] == x["running"] ==
            x["waiting"] == 0 and x["free"] == pages for x in state["replicas"]))


def case_integrity(meta, client, trace, p):
    arm = client["arm"]
    expected = dict(chunk_budget=None if arm == "A" else p["chunk_budget"],
                    max_num_batched_tokens=p["chunk_budget"], max_num_seqs=p["max_num_seqs"],
                    pages=p["gpu_pages"], router=p["router"], max_active=p["max_active"],
                    prefix_cache=p["prefix_cache"], journal=arm == "C", cpu_pages=p["cpu_pages"])
    require(meta["config"] == expected, "service arm configuration")
    require(meta["initial"] == client["initial"] and idle(meta["initial"], p["gpu_pages"]) and
            meta["initial"]["completed"] == meta["empty_hash_entries"] == 0, "initial logical cache/state")
    for key in ("before", "after"):
        require(idle(client[key], p["gpu_pages"]), f"service {key} counters")
    require(meta["final"] == client["after"] and 0 < meta["peak_step_tokens"] <= p["chunk_budget"] and
            meta["steps_including_warmup"] > 0, "drain or step budget")
    warm = client["warmup"]
    require(len(warm) == len(trace["warmup"]) and len(warm) == client["before"]["completed"], "warm-up count")
    for a, b in zip(warm, trace["warmup"]):
        require(a["id"] == b["id"] and a["input_sha256"] == b["input_sha256"] and
                a["outcome"] == "done" and a["status"] == 200, "warm-up case")
    if all(row["outcome"] in ("done", "rejected") for row in client["rows"]):
        completed = sum(row["outcome"] == "done" for row in client["rows"])
        require(client["after"]["completed"]-client["before"]["completed"] == completed and
                client["after"]["cancelled"] == client["before"]["cancelled"], "HTTP completion counters")
    # The client wall boundary excludes metric/replay probes after the final SSE response.
    start = client["start_unix"]
    require(meta["start_unix_ns"]/1e9 <= start <= client["end_unix"] <= meta["end_unix_ns"]/1e9 and
            client["end_unix"] + .005 >= start + client["wall_ms"]/1000, "client vs server time window")


def check_journal(folder, client):
    rows = client["warmup"] + client["rows"]
    if client["arm"] != "C":
        require(client["journal_replay_check"] is None and all(not any(row["token_event_ids"])
                and row["done_event_id"] is None for row in rows), "unexpected durable SSE IDs")
        return 0
    ledger = read(folder / "journal.json")
    require((ledger["mode"], ledger["synchronous"], ledger["integrity"]) == ("wal", 2, "ok")
            and ledger["storage"] and ledger["wal_bytes"] > 0, "SQLite durability/integrity")
    records = {str(entry["id"]): entry for entry in ledger["requests"]}
    require(len(records) == len(ledger["requests"]), "duplicate SQLite request IDs")
    with ExitStack() as stack:
        database = folder / "events.sqlite"
        if not database.exists():
            temporary = Path(stack.enter_context(TemporaryDirectory()))
            binary = gzip.decompress((folder / "events.sqlite.gz").read_bytes())
            database = temporary / "events.sqlite"
            database.write_bytes(binary)
        uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
        db = stack.enter_context(closing(sqlite3.connect(uri, uri=True)))
        require(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "archived database integrity")
        actual = {str(rid): dict(id=rid, status=status, last_event=last, events=[])
                  for rid, status, last in db.execute("SELECT id,status,last_event FROM requests")}
        for rid, seq, kind, payload in db.execute("SELECT request_id,seq,kind,payload FROM events "
                                                  "ORDER BY request_id,seq"):
            actual[str(rid)]["events"].append(dict(id=seq, event=kind, data=json.loads(payload)))
        require(actual == records, "archived SQLite rows disagree with the runtime event ledger")
    reported = set()
    total = 0
    for row in rows:
        rid = row["server_id"]
        if rid is None:
            continue
        require(rid in records and rid not in reported, "journal/client request ID mismatch")
        reported.add(rid)
        entry = records[rid]
        events = entry["events"]
        require([e["id"] for e in events] == list(range(1, entry["last_event"]+1)),
                f"journal request {rid} sequence gaps")
        token_ids = row["token_ids"]
        require(row["token_event_ids"] == list(range(1, len(token_ids)+1)) and
                [e["data"]["token_id"] for e in events[:len(token_ids)] if e["event"] == "token"]
                == token_ids, f"journal request {rid} token payload")
        if row["outcome"] == "done":
            require(len(events) == len(token_ids)+1 and row["done_event_id"] == len(events)
                    and entry["status"] == events[-1]["event"] == "done" and
                    events[-1]["data"]["reason"] == row["reason"] and
                    events[-1]["data"]["generated"] == len(token_ids), f"journal request {rid} final event")
        total += len(token_ids)
    # A lost response can leave an additional server-created journal record.
    if all(row["outcome"] in ("done", "rejected") for row in rows):
        require(reported == set(records), "extra SQLite records")
    sample = client["journal_replay_check"]
    if any(row["outcome"] == "done" for row in client["rows"]):
        require(sample and sample["verified"], "missing successful journal HTTP replay probe")
        snap = sample["snapshot"]
        require(records[str(snap["request_id"])]["events"] == snap["events"] and snap["status"] == "done",
                "HTTP replay disagrees with SQLite")
    return total


def measure(client, trace, target):
    rows = client["rows"]
    rate = client["rate"]
    require(finite(rate) and rate > 0, "invalid offered rate")
    require(client["count"] == len(rows) and 0 < len(rows) <= len(trace), "offered count")
    ttft, all_gaps, largest_gaps, end_to_end = [], [], [], []
    dispatch_lag, send_lag = [], []
    counts = Counter()
    latest = 0.0
    for i, row in enumerate(rows):
        req = trace[i]
        require(row["id"] == req["id"] == i and row["input_sha256"] == req["input_sha256"]
                and row["cohort"] == req["cohort"] and
                row["previous_prompt_prefix_pages"] == req["previous_prompt_prefix_pages"]
                and row["max_tokens"] == req["max_tokens"] and row["input_tokens"] == len(req["token_ids"]),
                f"request {i} identity/budget")
        planned, dispatch, sent, end = (row[k] for k in ("planned_ms", "dispatch_ms", "sent_ms", "end_ms"))
        require(all(finite(t) for t in (planned, dispatch, end)) and
                math.isclose(planned, i*1000/rate, abs_tol=1e-5) and planned-.001 <= dispatch <= end,
                f"request {i} dispatch/end timeline")
        dispatch_lag.append(dispatch - planned)
        if sent is not None:
            require(finite(sent) and dispatch <= sent <= end, f"request {i} send")
            send_lag.append(sent - planned)
        headers = row["headers_ms"]
        if headers is not None:
            require(sent is not None and finite(headers) and sent <= headers <= end,
                    f"request {i} HTTP response before send")
        latest = max(latest, end)
        status, outcome = row["status"], row["outcome"]
        require(outcome in ("done", "rejected", "timeout", "error"), f"request {i} unclassified end")
        counts[outcome] += 1
        times, ids = row["token_times_ms"], row["token_ids"]
        require(len(times) == len(ids) <= row["max_tokens"] and all(finite(t) for t in times)
                and times == sorted(times) and (not times or dispatch <= times[0] <= times[-1] <= end),
                f"request {i} token timeline")
        if times:
            require(status == 200 and row["headers_ms"] is not None
                    and dispatch <= row["headers_ms"] <= times[0], f"request {i} streaming headers")
        if outcome == "rejected":
            require(status == 429 and not times, f"request {i} rejection")
        if outcome != "done":
            counts["partial_stream_tokens"] += len(times)
            continue
        require(status == 200 and times and sent is not None, f"request {i} incomplete success")
        require(row["reason"] == "eos" or (row["reason"] == "length" and len(times) == row["max_tokens"]),
                f"request {i} stop reason or token count")
        first = times[0] - planned
        gaps = [b - a for a, b in zip(times, times[1:])]
        max_gap = max(gaps, default=0.0)
        ttft.append(first)
        all_gaps.extend(gaps)
        largest_gaps.append(max_gap)
        end_to_end.append(end - planned)
        counts["tokens"] += len(times)
        ttft_miss, gap_miss = first > target["ttft_ms"], max_gap > target["gap_ms"]
        if ttft_miss and gap_miss:
            counts["both_miss"] += 1
        elif ttft_miss:
            counts["ttft_only_miss"] += 1
        elif gap_miss:
            counts["gap_only_miss"] += 1
        else:
            counts["met"] += 1
    require(latest > 0 and math.isclose(latest, client["wall_ms"], abs_tol=1e-5), "wall boundary")
    observed = len(rows)
    result = {k: counts[k] for k in (*COUNTS[1:], *MISSES, "tokens", "partial_stream_tokens")}
    result.update(offered=observed, met_fraction=counts["met"] / observed,
                  goodput_req_s=counts["met"]*1000/latest, wall_s=latest/1000,
                  ttft_p95_ms=p95(ttft), itl_p95_ms=p95(all_gaps),
                  max_gap_per_request_p95_ms=p95(largest_gaps), end_to_end_p95_ms=p95(end_to_end),
                  dispatch_lag_p95_ms=p95(dispatch_lag), dispatch_lag_max_ms=max(dispatch_lag),
                  send_lag_p95_ms=p95(send_lag), send_lag_max_ms=max(send_lag, default=None),
                  observed_sends=len(send_lag))
    key = target["lag_clock"] + "_lag_"
    result["client_valid"] = (len(send_lag) == observed if target["lag_clock"] == "send" else True) and (
        result[key + "p95_ms"] <= target["lag_p95_ms"] and result[key + "max_ms"] <= target["lag_max_ms"])
    result["slo_pass"] = counts["met"] >= math.ceil(observed*target["required_fraction"]-1e-10)
    return result


def summarize_rates(chosen):
    by_rate = {}
    for rate in sorted({r for r, _, _ in chosen}):
        arms = {}
        for arm in ARMS:
            rows = [chosen.get((rate, t, arm)) for t in TRIALS]
            sets = [row for row in rows if row is not None]
            passed = sum(row["slo_pass"] for row in sets)
            verdict = ("incomplete" if len(sets) != len(TRIALS)
                       else "pass" if passed == len(TRIALS)
                       else "fail_all" if not passed else "mixed")
            arms[arm] = {"valid_rounds": len(sets), "passing_rounds": passed, "verdict": verdict,
                         "metrics": {k: band([v[k] if v else None for v in rows]) for k in METRICS}}
        effects = {}
        for left, right in (("B", "A"), ("C", "B")):
            pairs = [(chosen.get((rate, t, left)), chosen.get((rate, t, right))) for t in TRIALS]
            effects[left + "_minus_" + right] = {
                key: band([a[key]-b[key] if a and b and a[key] is not None and b[key] is not None
                           else None for a, b in pairs]) for key in METRICS}
        by_rate[rate] = {"arms": arms, "paired": effects}
    return by_rate


def capacity(by_rate, arm):
    # A later passing point is reported separately, never bridged across an inconclusive or failed step.
    series = [(rate, value["arms"][arm]["verdict"]) for rate, value in sorted(by_rate.items())]
    passed, upper, failure, later_passes = None, None, None, []
    for rate, verdict in series:
        if upper is None and verdict == "pass":
            passed = rate
        elif upper is None:
            upper = {"rate": rate, "verdict": verdict}
        elif verdict == "pass":
            later_passes.append(rate)
        if failure is None and verdict == "fail_all":
            failure = rate
    return {"max_contiguous_all_rounds_pass_rate": passed, "next_not_all_passed": upper,
            "first_all_rounds_failed": failure, "higher_noncontiguous_pass_rates": later_passes}


def check_fingerprint(path, digest):
    data = path.read_bytes()
    # A clone with autocrlf can differ only in line endings from the tested Linux sources.
    lf = data.replace(b"\r\n", b"\n")
    require(digest in {hashlib.sha256(s).hexdigest() for s in (data, lf, lf.replace(b"\n", b"\r\n"))},
            f"source fingerprint {path}")


def check_environment(root, trace_digest, protocol, nano=None, partial=False):
    env = read(root / "environment.json")
    worker = env["worker"]
    require(env["device_uuid"] == protocol["uuid"] and worker["dtype"] == protocol["dtype"] and
            worker["max_model_len"] == protocol["context_limit"] and "4090" in worker["gpu"] and
            Path(env["model"]).name.lower() == protocol["model"].lower() and
            env["trace_sha256"] == trace_digest and
            env["protocol_sha256"] == hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest(),
            "model/device/trace/protocol identity")
    snapshot = root / "measured-sources.tar.gz"
    public_snapshot = root / "http-sources.tar.gz"
    if public_snapshot.exists():
        manifest = read(root / "http-source-manifest.json")
        require(hashlib.sha256(public_snapshot.read_bytes()).hexdigest() == manifest["archive_sha256"],
                "HTTP source archive digest")
        with tarfile.open(public_snapshot, "r:gz") as tar:
            names = sorted(tar.getnames())
            require(names == manifest["members"] and
                    sorted(n for n in names if n.startswith(("engine/", "experiments/"))) == manifest["python_sources"],
                    "HTTP source archive members")
            for name in manifest["python_sources"]:
                require(hashlib.sha256(tar.extractfile(name).read()).hexdigest() == env["source_sha256"][name],
                        f"measured HTTP source fingerprint {name}")
    elif snapshot.exists():
        with tarfile.open(snapshot, "r:gz") as tar:
            for name, digest in env["source_sha256"].items():
                require(hashlib.sha256(tar.extractfile(name).read()).hexdigest() == digest,
                        f"source fingerprint {name}")
    else:
        require(partial, "missing measured source snapshot")
        repo = Path(__file__).resolve().parents[1]
        for name, digest in env["source_sha256"].items():
            check_fingerprint(repo / name, digest)
    nano_manifest = root / "nano-source.json"
    if not nano_manifest.is_file() and protocol.get("mode") == "one_rate_followup":
        nano_manifest = root.parent / nano_manifest.name
    pinned = read(nano_manifest)
    require("nanovllm/engine/scheduler.py" in env["nano_sha256"] and
            pinned["sha256"] == env["nano_sha256"] and
            pinned["matched_python_files"] == len(env["nano_sha256"]) and bool(env["packages"]["torch"]),
            "nano source manifest vs measured runtime")
    if nano is not None:
        for name, digest in env["nano_sha256"].items():
            check_fingerprint(nano / name, digest)
    if protocol.get("mode") == "one_rate_followup" and (root.parent / "environment.json").exists():
        first = read(root.parent / "environment.json")
        for name in ("device_uuid", "model", "trace_sha256", "nano_sha256", "packages", "sqlite", "storage"):
            require(env[name] == first[name], f"independent reference changed {name}")
        for name, digest in first["source_sha256"].items():
            if name != "experiments/run_http_slo.py":
                require(env["source_sha256"][name] == digest, f"independent reference changed {name}")
        original = read(root.parent / "protocol.json")
        for key in ("gpu_pages", "page_tokens", "chunk_budget", "max_num_seqs", "max_active",
                    "context_limit", "prefix_cache", "router", "cpu_pages", "output_limit", "count",
                    "rounds", "ttft_limit_ms", "max_gap_limit_ms", "min_slo_fraction",
                    "max_sent_lag_p95_ms", "max_sent_lag_ms", "retry_invalid_trio"):
            require(original[key] == protocol[key], f"reference changed frozen setting {key}")
    return worker["worker_pid"]


def check_grid(grid, rows, protocol):
    by_path = {r["path"]: r for r in rows}
    require(len(by_path) == len(rows), "duplicate case paths")
    visited = []
    chosen = {}
    first = {}
    for trial in grid:
        phase, rate, rnd, attempt = (trial[k] for k in ("phase","rate","round","attempt"))
        group = (phase, rate, rnd)
        require(rnd in TRIALS and trial["order"] == protocol["rounds"][rnd-1] and
                set(trial["arms"]) == set(ARMS), f"{group}: three arms and balanced order")
        require((attempt == 1 and group not in first) or (attempt == 2 and first.get(group) is False and
                group not in chosen), f"{group}: repeated or unwarranted attempt")
        selected = {}
        for arm in trial["order"]:
            observed = trial["arms"][arm]
            row = by_path[observed["folder"]]
            require((row["phase"],row["rate"],row["round"],row["attempt"],row["arm"]) ==
                    (*group,attempt,arm) and row["met"] == observed["met"] and
                    row["offered"] == observed["arrivals"] and row["slo_pass"] == observed["passed"] and
                    row["client_valid"] == observed["client_valid"], f"{group}: grid differs from raw case")
            selected[arm] = row
            visited.append(row)
        valid = all(r["client_valid"] for r in selected.values())
        require(trial["valid"] == valid, f"{group}: grid client validity")
        if attempt == 1:
            first[group] = valid
        if valid or attempt == 2:
            chosen[group] = selected if valid else None
    require(set(first) == set(chosen) and len(visited) == len(rows) and
            len({r["path"] for r in visited}) == len(rows), "missing complete arm or paired retry")
    require(all(a["end_ns"] <= b["start_ns"] for a,b in zip(visited, visited[1:])), "execution order")
    if protocol.get("mode") == "one_rate_followup":
        require(protocol["reference_rates"] == [1], "follow-up reference rate")
        require(list(chosen) == [("followup", 1, t) for t in TRIALS],
                "missing or unexpected independent low-rate measurement")
        return
    pilot_key = ("pilot", protocol["pilot_rate"], 1)
    pilot = chosen[pilot_key]
    expected_groups = [pilot_key]
    if pilot and all(r["slo_pass"] for r in pilot.values()):
        outcomes = {}
        first_fail = {}
        for rate in protocol["coarse_rates"]:
            done = len(first_fail) == len(ARMS)
            keys = [("coarse",rate,t) for t in TRIALS]
            require(all(k in chosen for k in keys), f"required coarse point missing at {rate}")
            expected_groups.extend(keys)
            sets = [chosen[k] for k in keys]
            verdicts = {a: (all(s[a]["slo_pass"] for s in sets) if all(sets) else None) for a in ARMS}
            outcomes[rate] = verdicts
            for a,v in verdicts.items():
                if v is False:
                    first_fail.setdefault(a, rate)
            if done:
                break
        rates = list(outcomes)
        mid = set()
        for arm, rate in first_fail.items():
            i = rates.index(rate)
            if i and outcomes[rates[i-1]][arm] is True:
                mid.add((rates[i-1]+rate)/2)
        for rate in sorted(mid):
            expected_groups.extend(("fine",rate,t) for t in TRIALS)
    require(expected_groups == list(chosen), "pilot/coarse/fine coverage or frozen order mismatch")


def check(root, partial=False, nano=None):
    protocol = read(root / "protocol.json")
    targets = dict(ttft_ms=protocol["ttft_limit_ms"], gap_ms=protocol["max_gap_limit_ms"],
                   required_fraction=protocol["min_slo_fraction"], lag_clock="send",
                   lag_p95_ms=protocol["max_sent_lag_p95_ms"], lag_max_ms=protocol["max_sent_lag_ms"])
    trace_path = root / "trace.json"
    trace = read(trace_path)
    check_trace(trace, protocol)
    trace_digest = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    manifest = root / "model.sha256"
    if not manifest.is_file() and protocol.get("mode") == "one_rate_followup":
        manifest = root.parent / manifest.name
    weights = {name: digest for digest, name in (line.split(maxsplit=1) for line in
               manifest.read_text().splitlines())}
    require(weights["tokenizer.json"] == trace["tokenizer_sha256"] and "config.json" in weights and
            sum(n.endswith(".safetensors") for n in weights) > 0, "model/tokenizer manifest")
    worker_pid = check_environment(root, trace_digest, protocol, nano, partial)
    all_rows, packs, pilot = [], defaultdict(dict), []
    for case_path in sorted([*root.glob("pilot/*/case.json"), *root.glob("rounds/*/case.json")]):
        client_path = case_path.parent / "client.json"
        if not client_path.is_file() and not (case_path.parent / "client.json.gz").is_file():
            if partial:
                continue
            raise ValueError(f"missing client record: {case_path.parent}")
        meta, client = read(case_path), read(client_path)
        arm, rate, trial = (client[k] for k in ("arm", "rate", "round"))
        label = case_path.parent.relative_to(root).as_posix()
        require(arm in ARMS and all(meta[k] == client[k] for k in ("arm", "rate", "round")),
                f"{label}: wrong case identity")
        if partial and "final" not in meta:
            continue
        require(client["trace_sha256"] == trace_digest and meta["worker_pid"] == worker_pid,
                f"{label}: trace or worker identity")
        case_integrity(meta, client, trace, protocol)
        journal_tokens = check_journal(case_path.parent, client)
        metrics = measure(client, trace["requests"], targets)
        attempt = meta.get("attempt", 1)
        is_pilot = meta["phase"] == "pilot"
        require(client["count"] == protocol["pilot_count" if is_pilot else "count"],
                f"{label}: wrong offered count")
        record = dict(path=label, start_ns=meta["start_unix_ns"], end_ns=meta["end_unix_ns"],
                      ledger_matched_tokens_including_warmup=journal_tokens,
                      phase=meta["phase"], rate=rate, round=trial, arm=arm, attempt=attempt,
                      selected=False, trace_sha256=client["trace_sha256"], **metrics)
        all_rows.append(record)
        if is_pilot:
            pilot.append(record)
        else:
            require(trial in TRIALS and arm not in packs[rate, trial, attempt], f"{label}: duplicate arm")
            packs[rate, trial, attempt][arm] = record
    require(bool(all_rows), "no finished HTTP cases")
    if not partial:
        check_grid(read(root / "grid.json"), all_rows, protocol)
    chosen = {}
    for (rate, trial, attempt), pack in sorted(packs.items()):
        if set(pack) != set(ARMS):
            require(partial, f"incomplete attempt at {rate}/{trial}/{attempt}")
            continue
        if not all(r["client_valid"] for r in pack.values()):
            continue
        require((rate, trial, "A") not in chosen, "more than one complete valid attempt per trio")
        for arm, row in pack.items():
            row["selected"] = True
            chosen[rate, trial, arm] = row
    by_rate = summarize_rates(chosen)
    # Keep rates with exhausted invalid attempts and no usable repeat in the ordered grid.
    for rate, _, _ in packs:
        if rate not in by_rate:
            blank = {(rate, t, a): None for t in TRIALS for a in ARMS}
            by_rate.update(summarize_rates(blank))
    caps = {arm: capacity(by_rate, arm) for arm in ARMS}
    common_caps = [caps[a]["max_contiguous_all_rounds_pass_rate"] for a in ARMS]
    common = None if any(r is None for r in common_caps) else min(common_caps)
    differences = {}
    for left, right in (("B", "A"), ("C", "B")):
        lo = caps[left]["max_contiguous_all_rounds_pass_rate"]
        ro = caps[right]["max_contiguous_all_rounds_pass_rate"]
        differences[f"{left}_minus_{right}"] = lo-ro if lo is not None and ro is not None else None
    result = dict(criteria=targets, official_observed_rates=sorted(by_rate),
                  case_count=len(all_rows), selected_case_count=len(chosen), pilot=pilot,
                  capacity=caps, measured_grid_capacity_difference=differences,
                  highest_common_pass_rate=common, rates=by_rate)
    return result, sorted(all_rows, key=lambda r: (r["phase"]!="pilot",r["rate"],r["round"],r["attempt"],r["arm"]))


def as_csv(rows, fields):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def paired_rows(rates):
    for rate, value in sorted(rates.items()):
        for comparison, data in value["paired"].items():
            for index, trial in enumerate(TRIALS):
                yield {"rate": rate, "round": trial, "contrast": comparison,
                       **{k: v["rounds"][index] for k, v in data.items()}}


def level_rows(rates):
    for rate, value in sorted(rates.items()):
        for arm, stats in value["arms"].items():
            row = dict(rate=rate, arm=arm, verdict=stats["verdict"], valid_rounds=stats["valid_rounds"],
                       passing_rounds=stats["passing_rounds"])
            for metric in ("met", "met_fraction", "goodput_req_s", "ttft_p95_ms", "itl_p95_ms"):
                for measure in ("median", "min", "max"):
                    row[f"{metric}_{measure}"] = stats["metrics"][metric][measure]
            yield row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--nano", type=Path, help="also compare the pinned nano-vLLM checkout's source hashes")
    cli.add_argument("--write", action="store_true", help="write reproducible JSON/CSV summaries")
    cli.add_argument("--partial", action="store_true", help="inspect only completed cases; do not publish capacity")
    args = cli.parse_args()
    root = args.directory
    summary, rows = check(root, args.partial, args.nano)
    if args.partial:
        require(not args.write, "refusing to publish a partial run")
        print(json.dumps({"preliminary": True, "cases": len(rows), "last_case": rows[-1]}, indent=2))
        return
    output = {
        "summary.json": json.dumps(summary, indent=2, allow_nan=False) + "\n",
        "rounds.csv": as_csv(rows, ["phase","rate","round","arm","attempt","selected","client_valid",
                                    "slo_pass",*METRICS,"observed_sends","partial_stream_tokens",
                                    "ledger_matched_tokens_including_warmup","start_ns","end_ns","path"]),
        "paired.csv": as_csv(paired_rows(summary["rates"]), ["rate","round","contrast",*METRICS]),
        "rates.csv": as_csv(level_rows(summary["rates"]), ["rate","arm","verdict","valid_rounds","passing_rounds",
                            *(f"{metric}_{value}" for metric in ("met","met_fraction","goodput_req_s",
                              "ttft_p95_ms","itl_p95_ms") for value in ("median","min","max"))]),
    }
    for name, content in output.items():
        path = root / name
        if args.write:
            path.write_text(content, encoding="utf8", newline="")
        else:
            require(path.read_text(encoding="utf8") == content, f"archived {name} changed")
    print(f"OK: {len(rows)} raw HTTP cases, {summary['selected_case_count']} selected paired arms")


if __name__ == "__main__":
    main()
