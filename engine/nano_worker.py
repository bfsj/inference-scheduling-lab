"""One independent Qwen3 replica. Uses nano-vLLM's real prefill/decode kernels."""

import os
import traceback

import torch
import torch.distributed as dist
from nanovllm.config import Config
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.utils.loader import load_model

from engine.chunked_prefill import DecodeQuery
from engine.worker_pages import WorkerPageStore


class ReplicaRunner(ModelRunner):
    def __init__(self, config, device, pages):
        self.config = config
        self.rank = 0
        self.world_size = 1
        self.block_size = config.kvcache_block_size
        self.enforce_eager = True
        self.sampler = lambda logits, temperatures: logits.argmax(dim=-1)
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1)
        hf = config.hf_config
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(hf.dtype)
            with torch.device("cuda"):
                self.model = Qwen3ForCausalLM(hf)
                load_model(self.model, config.model)
                self.warmup_model()
                self.kv_cache = torch.empty(2, hf.num_hidden_layers, pages, self.block_size,
                                            hf.num_key_value_heads, hf.head_dim)
                layers = [m for m in self.model.modules() if hasattr(m, "k_cache")]
                if len(layers) != hf.num_hidden_layers:
                    raise ValueError("unexpected Qwen3 attention layout")
                for index, layer in enumerate(layers):
                    layer.k_cache, layer.v_cache = self.kv_cache[:, index].unbind()
        finally:
            torch.set_default_dtype(previous)


def worker(conn, device, model, pages, max_model_len=1024):
    try:
        config = Config(model, max_num_batched_tokens=4096, max_model_len=max_model_len, max_num_seqs=16)
        runner = ReplicaRunner(config, device, pages)
        cpu_pages = WorkerPageStore(runner.kv_cache)
        props = torch.cuda.get_device_properties(device)
        conn.send(("ready", {"device": device, "gpu": props.name, "torch": str(torch.__version__),
                             "dtype": str(config.hf_config.dtype),
                             "kv_bytes": runner.kv_cache.nbytes, "max_model_len": config.max_model_len,
                             "worker_pid": os.getpid()}))
        while True:
            message = conn.recv()
            if message is None:
                break
            if message[0] == "prefix_pages":
                conn.send(("page_ack", cpu_pages.handle(message)))
                continue
            audited = message[0] == "audited_batch"
            if audited:
                _, seqs, prefill = message
                cached = [s.num_cached_tokens for s in seqs]
                tables = [s.block_table[:n // runner.block_size] for s, n in zip(seqs, cached)]
            else:
                seqs, prefill = message
            for seq in seqs:
                seq.temperature = 1.0
            if prefill and not seqs[0].token_ids:
                # Decode rows lead mixed batches. Their IPC representation has
                # last_token only; K/V for earlier positions is already paged.
                seqs = [s if s.token_ids else DecodeQuery(s) for s in seqs]
            ids = runner.run(seqs, prefill)
            if audited:
                conn.send(("audited_tokens", dict(ids=ids, cached_tokens=cached, cached_page_ids=tables)))
            else:
                conn.send(("tokens", ids))
    except BaseException:
        conn.send(("error", traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        conn.close()
