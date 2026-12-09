"""Paired dual-replica routing x host prefix cache replay on fixed session histories."""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

from engine.workload import Request, fingerprint


ARMS = (("work", False), ("capacity", False), ("work", True), ("capacity", True))
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
PAGE = 256
BUDGET = 128
TTFT_MS = 250
GAP_MS = 100


def session_trace(seed=17):
    """Four visits by 16 sessions, interspersed with 64 one-off prompts.

    Each short/long session has one/three complete reusable pages. Follow-up
    prompts extend their preceding prompt by its scripted reply and next turn.
    A unique first token per session/one-off prevents unintended cross-session hits.
    """
    rng = random.Random(seed)
    prompts = {}
    scripted, tags, requests = {}, [], []
    for turn in range(4):
        sessions = list(range(16))
        rng.shuffle(sessions)
        for session in sessions:
            for one_off in (False, True):
                rid = len(requests)
                prefix_pages = 1 if session % 2 == 0 else 3
                if one_off:
                    prompt = [2000 + rid] + [rng.randrange(30, 2000) for _ in range(PAGE + 10)]
                    cohort = "cold"
                else:
                    if turn == 0:
                        prompts[session] = [3000 + session] + [
                            rng.randrange(30, 2000) for _ in range(PAGE * prefix_pages - 1)]
                    prompt = prompts[session] + [rng.randrange(30, 2000) for _ in range(12)]
                    cohort = "cold" if turn == 0 else ("return_short" if prefix_pages == 1 else "return_long")
                cap = (4, 6, 8)[rid % 3]
                reply = [rng.randrange(30, 2000) for _ in range(cap)]
                if not one_off:
                    prompts[session] = prompt + reply
                scripted[rid] = reply
                tags.append(dict(session=None if one_off else session, turn=None if one_off else turn))
                requests.append(Request(rid, rid // 8 * 8000 / 36, cohort, tuple(prompt), cap))
    return requests, scripted, tags


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def freeze_trace(out, seed):
    rows, forced, tags = session_trace(seed)
    with (out / "trace.jsonl").open("x", encoding="utf8") as f:
        for r, tag in zip(rows, tags, strict=True):
            print(json.dumps(dict(**asdict(r), **tag, forced_output=forced[r.id]),
                             separators=(",", ":")), file=f)
    return rows, forced


def environment(model, pages, cpu_pages):
    import nanovllm

    root = Path(__file__).resolve().parents[1]
    pinned = Path(nanovllm.__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "-C", str(pinned), "rev-parse", "HEAD"], text=True).strip()
    if commit != "bb823b3e06983d71485a8e1f23715ebd87d98ef8":
        raise ValueError(f"unexpected nano-vLLM revision {commit}")
    files = [p for folder in ("engine", "experiments") for p in (root / folder).glob("*.py")]
    return dict(model=model.name, host=platform.node(), python=platform.python_version(),
                nano_commit=commit, packages={k: metadata.version(k) for k in
                                               ("torch", "transformers", "triton", "flash-attn")},
                visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), gpu_pages=pages, cpu_pages=cpu_pages,
                page_tokens=PAGE, step_budget=BUDGET, ttft_target_ms=TTFT_MS, max_gap_target_ms=GAP_MS,
                config_sha256=hashlib.sha256((model / "config.json").read_bytes()).hexdigest(),
                source_sha256={p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(files)})


def run(args):
    from nanovllm.config import Config
    from experiments.replica_bench import replay, replicas

    args.out.mkdir(parents=True, exist_ok=False)
    requests, forced = freeze_trace(args.out, args.seed)
    digest = fingerprint(requests)
    env = environment(args.model, args.pages, args.cpu_pages)
    env.update(trace_sha256=digest, trace_file_sha256=hashlib.sha256(
        (args.out / "trace.jsonl").read_bytes()).hexdigest(), seed=args.seed, order=ORDERS,
        start_unix=time.time(), page_bytes=36 * 1024**2)
    write_json(args.out / "environment.json", env)
    for pages in args.pages:
        cfg = Config(str(args.model), max_num_batched_tokens=BUDGET, max_model_len=1024,
                     max_num_seqs=16, num_kvcache_blocks=pages)
        hf = cfg.hf_config
        if (hf.num_hidden_layers, hf.num_key_value_heads, hf.head_dim, str(hf.dtype)) != (
                36, 8, 128, "torch.bfloat16"):
            raise ValueError("expected Qwen3-4B BF16 geometry")
        with replicas(args.devices, str(args.model), pages) as (conns, cards):
            if any("4090" not in c["gpu"] or c["kv_bytes"] != pages * env["page_bytes"] for c in cards):
                raise ValueError(f"unexpected hardware or physical KV allocation: {cards}")
            write_json(args.out / f"devices-{pages}.json", cards)
            # Each replay starts fresh logical/worker cache state. Warm all four code paths;
            # no warm-up record is included in formal measurements.
            for router, tier in ARMS:
                warm = requests[:8]
                replay(warm, conns, cfg, "guarded", router, TTFT_MS, GAP_MS, chunk_budget=BUDGET, audit_admission=True,
                       cpu_pages=args.cpu_pages if tier else 0, forced_outputs={r.id: forced[r.id] for r in warm})
            for trial, order in enumerate((*ORDERS, ORDERS[0]), 1):
                mode = "fixed" if trial <= len(ORDERS) else "free"
                for arm in order:
                    router, tier = ARMS[arm]
                    rows = []
                    start = time.time()
                    stats, outputs = replay(requests, conns, cfg, "guarded", router, TTFT_MS, GAP_MS,
                                            rows=rows, record_times=True, chunk_budget=BUDGET, audit_admission=True,
                                            cpu_pages=args.cpu_pages if tier else 0,
                                            forced_outputs=forced if mode == "fixed" else None)
                    end = time.time()
                    if mode == "fixed" and outputs != [forced[r.id] for r in requests]:
                        raise AssertionError("fixed-history replay departed from its script")
                    for row, tokens in zip(rows, outputs, strict=True):
                        row["output_ids"] = tokens
                    target = args.out / f"{pages}-{mode}-{trial}-{arm}.json"
                    write_json(target, dict(trace_sha256=digest, pages=pages, mode=mode, trial=trial,
                                            arm=arm, router=router, cpu_pages=args.cpu_pages if tier else 0,
                                            start_unix=start, end_unix=end, stats=stats, rows=rows))
                    print(target.name, "met", stats["slo_met"], "/", len(requests), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path(os.environ.get("MODEL", "/data/optics/JD/SN/models/Qwen3-4B")))
    p.add_argument("--out", type=Path, default=Path("joint"))
    p.add_argument("--devices", type=int, nargs=2, default=[0, 1], help="logical IDs after CUDA_VISIBLE_DEVICES")
    p.add_argument("--pages", nargs=2, type=int, default=[8, 24], help="GPU pages per replica at each pressure")
    p.add_argument("--cpu-pages", type=int, default=32, help="host pages per replica in enabled arms")
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if len(set(args.pages)) != 2 or min(args.pages) < 4 or args.cpu_pages < 1 or len(set(args.devices)) != 2:
        p.error("need distinct pressure settings, at least four GPU pages, positive host capacity and two GPUs")
    run(args)


if __name__ == "__main__":
    main()
