"""Paged attention only, after the KV update. All backends share BF16 inputs."""
import argparse
import json
import time
from pathlib import Path

import torch
import triton
import vllm
from vllm.vllm_flash_attn import flash_attn_varlen_func
from dot4 import GQA

SHAPES = {
    'boundary': [1, 16, 17, 257],
    'single': [1024],
    'equal': [1024] * 4,
    'mixed': [1024, 987, 950, 913],
    'long': [4096, 3093, 2065, 1067],
}
MODES = ('vllm_fa2', 'broadcast', 'dot')


def example(lengths, layout):
    batch = len(lengths)
    width = (max(lengths) + 15) // 16
    size = batch * width
    table = torch.randperm(size, dtype=torch.int32).reshape(batch, width)
    if batch > 1 and min(lengths) >= 32:
        table[1:, 0] = table[0, 0].item()
    table = table.to('cuda')
    lens = torch.tensor(lengths, device='cuda', dtype=torch.int32)
    cu = torch.arange(batch + 1, device='cuda', dtype=torch.int32)
    # Interleaved K and V, using the same logical view as FlashAttentionImpl.
    if layout == 'HND':
        kv = torch.randn((size, 8, 16, 256), device='cuda', dtype=torch.bfloat16).transpose(1, 2)
    else:
        kv = torch.randn((size, 16, 8, 256), device='cuda', dtype=torch.bfloat16)
    k, v = kv.split(128, -1)
    q = torch.randn((batch, 32, 128), device='cuda', dtype=torch.bfloat16)
    outputs = {name: torch.empty_like(q) for name in MODES}
    kernels = {name: GQA(name == 'dot') for name in MODES[1:]}

    def run(name):
        if name == 'vllm_fa2':
            flash_attn_varlen_func(q=q, k=k, v=v, cu_seqlens_q=cu, max_seqlen_q=1,
                                   seqused_k=lens, max_seqlen_k=max(lengths), block_table=table,
                                   softmax_scale=128**-.5, causal=True, fa_version=2, out=outputs[name])
        else:
            kernels[name](q, k, v, table, lens, outputs[name], max(lengths))

    ref = []
    for i, n in enumerate(lengths):
        pages = table[i, :(n+15)//16].long()
        kk, vv = (t[pages].reshape(-1, 8, 128)[:n].double().transpose(0, 1) for t in (k, v))
        qq = q[i].double().view(8, 4, 128)
        p = (qq @ kk.transpose(1, 2) * (128 ** -.5)).softmax(-1)
        ref.append((p @ vv).reshape(32, 128))
    return run, outputs, torch.stack(ref), list(k.stride())


def timed(fn, count):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(count):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / count


def main(dest):
    torch.manual_seed(107)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.inference_mode(), dest.open('x') as out:
        def emit(**row):
            print(json.dumps(dict(at=time.time(), **row)), file=out, flush=True)
        emit(kind='setup', device=torch.cuda.get_device_name(), vllm=vllm.__version__,
             torch=torch.__version__, triton=triton.__version__, seed=107, warm=20, repeats=200)
        for layout in ('HND', 'NHD'):
            for case, lengths in SHAPES.items():
                run, outputs, ref, strides = example(lengths, layout)
                graphs = {}
                for mode in MODES:
                    for _ in range(20):
                        run(mode)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        run(mode)
                    graphs[mode] = graph
                    outputs[mode].fill_(float('nan'))
                    graph.replay()
                    torch.testing.assert_close(outputs[mode].double(), ref, atol=.012, rtol=.015)
                    emit(kind='accuracy', case=case, layout=layout, mode=mode, lens=lengths, strides=strides,
                         max_err=(outputs[mode].double()-ref).abs().max().item())
                if case != 'boundary':
                    for i in range(6):
                        order = MODES[i//2:] + MODES[:i//2]
                        for mode in order[::1 if i%2==0 else -1]:
                            for _ in range(10):
                                graphs[mode].replay()
                            stream.synchronize()
                            start = time.time()
                            us = timed(graphs[mode].replay, 200)
                            emit(kind='timing', case=case, layout=layout, mode=mode,
                                 round=i+1, start=start, us=us)
                print('done', layout, case, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('output', type=Path)
    main(ap.parse_args().output)
