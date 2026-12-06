"""Freeze and replay a paced text workload through the real loopback HTTP/SSE service."""

import argparse
import asyncio
from contextlib import AsyncExitStack
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter, time
from urllib.parse import urlsplit

import aiohttp

from experiments.stream_load_probe import idle, metrics


PAGE = 256
FORMAL_SHAPES = ("short", "shared", "medium", "short", "long", "shared", "short", "medium")


def digest_ids(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def freeze(model, count):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    def entries(k, warmup):
        rows, seen = [], set()
        shapes = ("short", "shared", "medium", "long") if warmup else FORMAL_SHAPES
        for i in range(k):
            shape = shapes[i % len(shapes)]
            # The family label and ID appear at the start for independent tickets.
            # Only the shared manual places the changing ticket ID after a long prefix.
            family = "Warm-up" if warmup else "Customer support"
            ticket = f"{family} ticket {i:05d}. "
            common = f"{family} standard refund manual. " + (
                "Verify the receipt and compare the order amount with the payment record. " * 21)
            notes = "Compare the item total, delivery time and payment status with the receipt. "
            source = {"short": ticket, "medium": ticket + notes * 6,
                      "long": ticket + notes * 24, "shared": common + ticket}[shape]
            prompt = source + "List the next steps in order. First,"
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            blocks = [tuple(ids[:end]) for end in range(PAGE, len(ids), PAGE)]
            reusable = sum(block in seen for block in blocks)
            rows.append(dict(id=i, prompt=prompt, token_ids=ids, input_sha256=digest_ids(ids),
                             cohort=shape, max_tokens=8, previous_prompt_prefix_pages=reusable))
            seen.update(blocks)
        return rows, seen
    warmup, warm_keys = entries(4, True)
    requests, formal_keys = entries(count, False)
    if warm_keys & formal_keys or any(len(r["token_ids"])+r["max_tokens"] > 1024
                                      for r in warmup+requests):
        raise ValueError("warmup shares a reusable prefix or prompt exceeds the frozen context")
    return dict(schema_version=1, model=Path(model).name, page_tokens=PAGE, seed=None,
                arrival_rule="planned_ms[i] = i * 1000 / offered_requests_per_second",
                tokenizer_sha256=sha256((Path(model)/"tokenizer.json").read_bytes()).hexdigest(),
                warmup=warmup, requests=requests)


def start_trace():
    config = aiohttp.TraceConfig()
    def mark(key):
        async def callback(session, context, params):
            stamp = context.trace_request_ctx
            if stamp is not None:
                stamp[key] = perf_counter()
        return callback
    config.on_request_headers_sent.append(mark("sent"))
    config.on_connection_queued_start.append(mark("queue_start"))
    config.on_connection_queued_end.append(mark("queue_end"))
    config.on_connection_reuseconn.append(mark("reuse"))
    return config


async def stream_events(response):
    # stream_api emits UTF-8 JSON in one data line per completed SSE frame.
    event_id = event = data = None
    async for raw in response.content:
        line = raw.decode().rstrip("\r\n")
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            data = json.loads(line[6:])
        elif line.startswith("id: "):
            event_id = int(line[4:])
        elif not line and event is not None:
            yield event, data, event_id
            event_id = event = data = None


async def request(session, url, item, origin, offset):
    target = origin + offset / 1000
    if target > perf_counter():
        await asyncio.sleep(max(0, target-perf_counter()))
    def elapsed():
        return (perf_counter()-origin)*1000
    row = dict(id=item["id"], cohort=item["cohort"], input_tokens=len(item["token_ids"]),
               input_sha256=item["input_sha256"], max_tokens=item["max_tokens"],
               previous_prompt_prefix_pages=item["previous_prompt_prefix_pages"],
               planned_ms=offset, dispatch_ms=elapsed(), sent_ms=None, headers_ms=None,
               end_ms=None, status=None, server_id=None, reason=None, error=None, outcome="error",
               token_times_ms=[], token_ids=[], token_event_ids=[], done_event_id=None)
    stamp = {}
    try:
        async with session.post(url+"/generate", json={"prompt":item["prompt"],
                                "max_tokens":item["max_tokens"]}, trace_request_ctx=stamp) as resp:
            row.update(headers_ms=elapsed(), status=resp.status,
                       server_id=resp.headers.get("X-Request-ID"))
            if resp.status != 200:
                row["error"] = (await resp.text())[:400]
                row["outcome"] = "rejected" if resp.status == 429 else "error"
            else:
                if resp.content_type != "text/event-stream" or row["server_id"] is None:
                    raise ValueError("invalid stream response")
                async for event, data, event_id in stream_events(resp):
                    received = elapsed()
                    if event == "token":
                        row["token_times_ms"].append(received)
                        row["token_ids"].append(data["token_id"])
                        row["token_event_ids"].append(event_id)
                    elif event == "done":
                        length = len(row["token_ids"])
                        reason = data["reason"]
                        if (data["generated"] != length or not 0 < length <= item["max_tokens"]
                                or reason not in ("length","eos")
                                or reason=="length" and length!=item["max_tokens"]):
                            raise ValueError("invalid final token count or stop reason")
                        row.update(outcome="done", reason=reason, end_ms=received, done_event_id=event_id)
                        break
                    else:
                        raise ValueError(f"SSE {event}: {data}")
                else:
                    raise ValueError("stream ended before done")
    except asyncio.TimeoutError:
        row.update(outcome="timeout", error="HTTP request timeout")
    except (aiohttp.ClientError, OSError, ValueError, TypeError, KeyError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    if "sent" in stamp:
        row["sent_ms"] = (stamp["sent"]-origin)*1000
    row["socket_reused"] = "reuse" in stamp
    row["connector_queue_start_ms"] = (stamp["queue_start"]-origin)*1000 if "queue_start" in stamp else None
    row["connector_queue_end_ms"] = (stamp["queue_end"]-origin)*1000 if "queue_end" in stamp else None
    if row["end_ms"] is None:
        row["end_ms"] = elapsed()
    return row


async def wait_idle(session, url, seconds=60):
    deadline = perf_counter()+seconds
    while True:
        state = await metrics(session, url)
        if idle(state) or not state["healthy"] or perf_counter() > deadline:
            return state
        await asyncio.sleep(.05)


async def replay(args):
    trace_bytes = args.trace.read_bytes()
    trace = json.loads(trace_bytes)
    if args.count and args.count > len(trace["requests"]):
        raise ValueError("count exceeds frozen trace")
    items = trace["requests"][:args.count]
    if not items or [r["id"] for r in items] != list(range(len(items))):
        raise ValueError("missing or misordered request IDs")
    for item in items + trace["warmup"]:
        if digest_ids(item["token_ids"]) != item["input_sha256"]:
            raise ValueError("frozen input fingerprint mismatch")
    url = args.url.rstrip("/")
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with AsyncExitStack() as stack:
        observer = await stack.enter_async_context(aiohttp.ClientSession(timeout=timeout))
        initial = await metrics(observer, url)
        if not idle(initial):
            raise ValueError("expected fresh idle service")
        warm = []
        clients = []
        for i in range(len(items)):
            connector = aiohttp.TCPConnector(limit=1, keepalive_timeout=max(180,len(items)/args.rate+60))
            sess = aiohttp.ClientSession(connector=connector, timeout=timeout, trace_configs=[start_trace()])
            clients.append(await stack.enter_async_context(sess))
        for item in trace["warmup"]:
            row = await request(clients[0],url,item,perf_counter(),0.)
            warm.append(row)
            if row["outcome"]!="done":
                raise ValueError(f"warmup {row['id']} failed: {row['error']}")
        for i in range(0,len(clients),8):
            await asyncio.gather(*(metrics(c, url) for c in clients[i:i+8]))
        before = await wait_idle(observer,url)
        if not idle(before):
            raise ValueError("warmup did not drain")
        # Tasks and keep-alive sockets exist independently of prior completions.
        # Leave time for registering all timers before request 0 is due.
        start_unix = time()+.10
        origin = perf_counter()+.10
        rows = await asyncio.gather(*(request(sess,url,item,origin,i*1000/args.rate)
                                      for i,(item,sess) in enumerate(zip(items,clients,strict=True))))
        wall_ms = max(row["end_ms"] for row in rows)
        end_unix = time()
        after = await wait_idle(observer,url)
        replay_check = None
        if args.arm=="C":
            sample = next((row for row in rows if row["outcome"]=="done"),None)
            if sample:
                async with observer.get(f"{url}/requests/{sample['server_id']}/events") as response:
                    response.raise_for_status()
                    snap = await response.json()
                events = snap["events"]
                verified = ([e["data"]["token_id"] for e in events if e["event"]=="token"] == sample["token_ids"]
                            and [e["id"] for e in events]==sample["token_event_ids"]+[sample["done_event_id"]]
                            == list(range(1,len(sample["token_ids"])+2))
                            and events[-1]["event"] == "done" and snap["status"]=="done")
                replay_check = dict(id=sample["id"], server_id=sample["server_id"], verified=verified,
                                    snapshot=snap)
    return dict(schema_version=1,arm=args.arm,round=args.round,rate=args.rate,count=len(items),
                trace_sha256=sha256(trace_bytes).hexdigest(),timeout_seconds=args.timeout,
                start_unix=start_unix,end_unix=end_unix,wall_ms=wall_ms,url=url,initial=initial,
                warmup=warm,before=before,after=after,rows=rows,journal_replay_check=replay_check)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    f = commands.add_parser("freeze")
    f.add_argument("--model",type=Path,required=True)
    f.add_argument("--count",type=int,default=64)
    f.add_argument("--output",type=Path,required=True)
    r = commands.add_parser("run")
    r.add_argument("--url",required=True)
    r.add_argument("--trace",type=Path,required=True)
    r.add_argument("--rate",type=float,required=True)
    r.add_argument("--count",type=int)
    r.add_argument("--arm",choices="ABC",required=True)
    r.add_argument("--round",type=int,required=True)
    r.add_argument("--timeout",type=float,default=60.)
    r.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists() or (args.count is not None and args.count<1):
        cli.error("output must be new and count must be positive")
    if args.action=="run":
        url = urlsplit(args.url)
        if (url.scheme!="http" or url.hostname not in ("localhost","127.0.0.1","::1")
                or not isfinite(args.rate) or args.rate<=0 or args.timeout<=0):
            cli.error("use a loopback HTTP service, positive finite rate and timeout")
        result = asyncio.run(replay(args))
    else:
        result = freeze(args.model,args.count)
    with args.output.open("x",encoding="utf8") as out:
        json.dump(result,out,ensure_ascii=False,separators=(",",":"))
        out.write("\n")


if __name__=="__main__":
    main()
