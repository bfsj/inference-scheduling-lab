"""vLLM 0.32 V1 diagnostic worker extension, TP=DP=1.

Use --worker-extension-cls graph_count.Replay with GRAPH_GATE (initially
absent) and GRAPH_TRACE (JSONL) both absolute paths. After timed requests
drain, create the gate and leave the server idle for >=0.4 s before a separate
diagnostic batch. Remove the gate and drain between independent windows.
Counts completed Python CUDA graph replay submissions, not GPU completions.
num_tokens/num_reqs describe the *padded* dispatch shape. PIECEWISE often
lacks a request count and may replay many graphs in one target forward.
"""
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path


class Replay:
    """Importing this extension installs the observer in the worker process."""


def _install(gate, trace):
    import torch
    from vllm.forward_context import get_forward_context
    from vllm.v1.worker import gpu_model_runner as runner

    original = runner.record_function_or_nullcontext
    if getattr(original, "_target_replay_hook", False):
        return
    if not (gate.is_absolute() and trace.is_absolute() and gate != trace):
        raise ValueError("GRAPH_GATE and GRAPH_TRACE must be distinct absolute paths")

    enabled = False
    previous = float("-inf")

    @contextmanager
    def observe(scope):
        ctx = get_forward_context()
        desc = ctx.batch_descriptor
        counts = {}
        cls = torch.cuda.CUDAGraph
        replay = cls.replay
        owner = threading.get_ident()

        def counted(graph, *args, **kwargs):
            result = replay(graph, *args, **kwargs)
            if threading.get_ident() == owner:
                mode = get_forward_context().cudagraph_runtime_mode.name
                counts[mode] = counts.get(mode, 0) + 1
            return result

        with scope:
            start = time.time()
            cls.replay = counted
            try:
                yield
            finally:
                cls.replay = replay
            end = time.time()
        row = dict(pid=os.getpid(), start=start, end=end,
                   dispatch=ctx.cudagraph_runtime_mode.name,
                   replays=sum(counts.values()), by_mode=counts,
                   num_tokens=getattr(desc, "num_tokens", None),
                   num_reqs=getattr(desc, "num_reqs", None),
                   uniform=getattr(desc, "uniform", None))
        with trace.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    def scope(name):
        nonlocal previous, enabled
        wrapped = original(name)
        if name != "gpu_model_runner: forward":
            return wrapped
        now = time.monotonic()
        if now - previous > 0.2:
            enabled = gate.is_file()
        previous = now
        return observe(wrapped) if enabled else wrapped

    scope._target_replay_hook = True
    runner.record_function_or_nullcontext = scope


if os.getenv("GRAPH_GATE") and os.getenv("GRAPH_TRACE"):
    _install(Path(os.environ["GRAPH_GATE"]), Path(os.environ["GRAPH_TRACE"]))
