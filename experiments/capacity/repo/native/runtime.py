"""Shared Linux benchmark helpers for loopback services, monotonic client timings."""
from contextlib import contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def executable(name):
    return str(Path(sys.executable).parent / name)


def metadata(model):
    cfg = json.loads((model / "config.json").read_text())
    shape = {k: cfg[k] for k in ("model_type", "num_hidden_layers", "num_key_value_heads", "head_dim")}
    if tuple(shape.values()) != ("qwen3", 36, 8, 128):
        raise ValueError(f"Expected Qwen3-4B, got {shape}")
    return dict(gpu=os.getenv("CUDA_VISIBLE_DEVICES"), model=model.name, shape=shape,
                python=sys.version, versions={k: version(k) for k in ("torch","vllm","transformers","aiohttp")})


def vllm_args(model, port, budget, context, seqs, apc):
    return [executable("vllm"), "serve", str(model), "--host", "127.0.0.1",
            "--port", str(port), "--served-model-name", "bench", "--dtype", "bfloat16",
            "--max-model-len", str(context), "--max-num-seqs", str(seqs),
            "--max-num-batched-tokens", str(budget), "--gpu-memory-utilization", "0.72",
            "--enable-chunked-prefill", "--enforce-eager", "--generation-config", "vllm",
            "--enable-prefix-caching" if apc else "--no-enable-prefix-caching"]


@contextmanager
def service(cmd, port, log, path="/health", timeout=420):
    with log.open("x") as out:
        print(json.dumps(cmd), file=out, flush=True)
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent))
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)
        try:
            end = time.monotonic() + timeout
            while proc.poll() is None and time.monotonic() < end:
                try:
                    if path is None:
                        with socket.create_connection(("127.0.0.1", port), 1):
                            break
                    with urlopen(f"http://127.0.0.1:{port}{path}", timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(.5)
            else:
                raise RuntimeError(f"Startup failed, see {log}")
            yield f"http://127.0.0.1:{port}"
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=25)


def parse_event(msg):
    if msg == "[DONE]":
        return None
    d = json.loads(msg)
    if "error" in d:
        raise RuntimeError(str(d["error"]))
    return [token for choice in d.get("choices", []) for token in (choice.get("token_ids") or [])]


async def complete(session, url, req, scheduled, extra=None):
    import asyncio
    await asyncio.sleep(max(0, scheduled - time.perf_counter()))
    body = dict(model="bench", prompt=req["token_ids"], temperature=0, ignore_eos=True,
                max_tokens=req["max_tokens"], stream=True, return_token_ids=True,
                stream_options={"include_usage": True}, **(extra or {}))
    start = time.perf_counter()
    stamp = time.time()
    events = []
    usage = None
    done = False
    async with session.post(url + "/v1/completions", json=body) as response:
        if response.status != 200:
            raise RuntimeError(f"{response.status}: {(await response.text())[:500]}")
        async for raw in response.content:
            at = (time.perf_counter() - start) * 1000
            if not raw.startswith(b"data:"):
                continue
            msg = raw[5:].strip().decode()
            tokens = parse_event(msg)
            if tokens is None:
                done = True
                break
            if tokens:
                events.append([at, tokens])
            usage = json.loads(msg).get("usage") or usage
    if (not done or not usage or usage["completion_tokens"] != req["max_tokens"]
            or sum(len(e[1]) for e in events) != req["max_tokens"]
            or usage["prompt_tokens"] != len(req["token_ids"])):
        raise ValueError(f"Invalid SSE, id={req['id']}, usage={usage}, events={len(events)}")
    return dict(id=req["id"], start=stamp, end=time.time(), lag_ms=(start-scheduled)*1000,
                input_tokens=len(req["token_ids"]), events=events, usage=usage,
                e2e_ms=(time.perf_counter()-start)*1000)
