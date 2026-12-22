"""Replay the frozen mixed-output trace on native vLLM, no upstream code changes."""
import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import time

from runtime import complete, free_port, metadata, save, service, vllm_args

TRACE = Path(__file__).resolve().parents[1] / "results/http-long-output/trace.json"


async def replay(url, trace, root, index, rates):
    import aiohttp
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        for req in trace["warmup"]:
            await complete(session, url, req, time.perf_counter())
        for rate in rates:
            start = time.perf_counter() + .2
            rows = await asyncio.gather(*(complete(session, url, r, start+i/rate)
                                         for i, r in enumerate(trace["requests"])))
            save(root / f"{index}-{rate}.json", rows)
            print(f"round={index}, rate={rate}, requests={len(rows)}", flush=True)
            await asyncio.sleep(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    trace = json.loads(TRACE.read_bytes())
    if sha256((args.model / "tokenizer.json").read_bytes()).hexdigest() != trace["tokenizer_sha256"]:
        raise ValueError("Wrong tokenizer")
    args.out.mkdir(parents=True, exist_ok=False)
    # Paired crossover. Both settings use native chunked prefill and APC.
    budgets = [128, 1024] if args.smoke else [128, 1024, 1024, 128, 128, 1024]
    rates = [8] if args.smoke else [2, 8, 48]
    if args.smoke:
        trace["requests"] = trace["requests"][:4]
    save(args.out/"plan.json", dict(**metadata(args.model), trace=sha256(TRACE.read_bytes()).hexdigest(),
                                   budgets=budgets, rates=rates, smoke=args.smoke))
    for i, budget in enumerate(budgets):
        port = free_port()
        cmd = vllm_args(args.model, port, budget, 1024, 16, True)
        with service(cmd, port, args.out/f"server-{i}.log") as url:
            asyncio.run(replay(url, trace, args.out, i, rates if (i//2)%2 == 0 else rates[::-1]))


if __name__ == "__main__":
    main()
