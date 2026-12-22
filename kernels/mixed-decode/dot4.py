"""Decode-only GQA experiment. Buffers belong to a single stream and device.

Cache views are [block, token, kv_head, feature] and may have different
pitches from a dense tensor. The current token must already be in KV.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(q, k, v, table, lens, accs, peaks, sums,
             Q0: tl.constexpr, Q1: tl.constexpr, B0: tl.constexpr, B1: tl.constexpr,
             B2: tl.constexpr, T0: tl.constexpr, PAGE: tl.constexpr,
             PIECES: tl.constexpr, SEG: tl.constexpr, N: tl.constexpr,
             M: tl.constexpr, DOT: tl.constexpr):
    row, group, piece = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = tl.load(lens + row)
    rid = tl.arange(0, M)
    head = group * 4 + rid
    d = tl.arange(0, 128)
    queries = tl.load(q + row * Q0 + head[:, None] * Q1 + d[None, :],
                      mask=rid[:, None] < 4, other=0.)
    first = piece * SEG
    stop = tl.minimum(first + SEG, length)
    high = tl.full((M,), -float("inf"), tl.float32)
    norm = tl.full((M,), 0., tl.float32)
    acc = tl.full((M, 128), 0., tl.float32)
    # A 32-token tile can span multiple, non-adjacent 16-token pages.
    for i in range(first, stop, N):
        t = i + tl.arange(0, N)
        live = t < stop
        page = tl.load(table + row * T0 + t // PAGE, mask=live, other=0).to(tl.int64)
        offset = page * B0 + (t % PAGE) * B1 + group * B2
        address = offset[:, None] + d[None, :]
        keys = tl.load(k + address, mask=live[:, None], other=0.)
        values = tl.load(v + address, mask=live[:, None], other=0.)
        if DOT:
            score = tl.dot(queries, tl.trans(keys))
        else:
            score = tl.sum(queries[:, None, :].to(tl.float32)
                           * keys[None, :, :].to(tl.float32), axis=2)
        score = tl.where(live[None, :], score * 0.08838834764831845, -float("inf"))
        new_high = tl.maximum(high, tl.max(score, axis=1))
        prob = tl.exp(score - new_high[:, None])
        change = tl.exp(high - new_high)
        if DOT:
            weighted = tl.dot(prob.to(values.dtype), values)
        else:
            weighted = tl.sum(prob[:, :, None] * values[None, :, :].to(tl.float32), axis=1)
        acc = acc * change[:, None] + weighted
        norm = norm * change + tl.sum(prob, axis=1)
        high = new_high
    index = (row * 32 + head) * PIECES + piece
    tl.store(peaks + index, high, mask=rid < 4)
    tl.store(sums + index, norm, mask=rid < 4)
    tl.store(accs + index[:, None] * 128 + d[None, :], acc, mask=rid[:, None] < 4)


@triton.jit
def _merge(parts, peaks, sums, out, PIECES: tl.constexpr, WIDTH: tl.constexpr,
           OUT0: tl.constexpr, OUT1: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    s = tl.arange(0, WIDTH)
    d = tl.arange(0, 128)
    base = (row * 32 + head) * PIECES + s
    maximum = tl.load(peaks + base, mask=s < PIECES, other=-float("inf"))
    normalizer = tl.load(sums + base, mask=s < PIECES, other=0.)
    z = tl.max(maximum, 0)
    weights = tl.exp(maximum - z)
    denom = tl.sum(normalizer * weights, 0)
    acc = tl.load(parts + base[:, None] * 128 + d[None, :],
                  mask=s[:, None] < PIECES, other=0.)
    result = tl.sum(acc * weights[:, None], 0) / denom
    tl.store(out + row * OUT0 + head * OUT1 + d, result)


class GQA:
    """One query per active sequence, 32/8 heads, dimension 128, BF16."""
    def __init__(self, use_dot=True, span=256):
        assert span in (128, 256)
        self.use_dot, self.span = use_dot, span
        self.buffers = {}

    def __call__(self, q, k, v, table, lens, out, max_context):
        batch = q.size(0)
        assert q.is_cuda and q.dtype == k.dtype == v.dtype == out.dtype == torch.bfloat16
        assert q.shape == out.shape == (batch, 32, 128)
        assert k.shape == v.shape and k.shape[2:] == (8, 128)
        assert k.stride() == v.stride() and k.size(1) in (16, 32, 64, 128, 256)
        assert q.stride(-1) == k.stride(-1) == out.stride(-1) == 1
        assert table.dtype == lens.dtype == torch.int32 and table.stride(1) == lens.stride(0) == 1
        assert table.shape[0] == lens.shape[0] == batch and lens.ndim == 1
        assert 0 < max_context <= table.size(1) * k.size(1)
        assert q.device == k.device == v.device == table.device == lens.device == out.device
        splits = triton.cdiv(max_context, self.span)
        key = q.device, batch, splits
        if key not in self.buffers:
            shape = (batch, 32, splits)
            peak = torch.empty(shape, device=q.device, dtype=torch.float32)
            self.buffers[key] = torch.empty((*shape, 128), device=q.device, dtype=torch.float32), peak, torch.empty_like(peak)
        buffers = self.buffers[key]
        _partial[(batch, 8, splits)](
            q, k, v, table, lens, *buffers, q.stride(0), q.stride(1),
            k.stride(0), k.stride(1), k.stride(2), table.stride(0), k.size(1),
            splits, self.span, 32, 16 if self.use_dot else 4, self.use_dot, num_warps=4)
        _merge[(batch, 32)](*buffers, out, splits, triton.next_power_of_2(splits),
                            out.stride(0), out.stride(1), num_warps=1)
        return out
