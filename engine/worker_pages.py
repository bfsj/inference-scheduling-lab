"""Synchronous whole-page transfer of one worker's private model KV."""

from hashlib import sha256
from time import perf_counter_ns
from uuid import uuid4

import torch


class WorkerPageStore:
    def __init__(self, kv):
        # [K/V, layer, physical page, position, KV head, head dimension]
        self.kv = kv
        self.host = self.staging = None
        self.epoch = None
        self.versions = []
        sample = kv[:, :, 0]
        self.page_bytes = sample.numel() * sample.element_size()

    def reset(self, capacity):
        if type(capacity) is not int or capacity < 0:
            raise ValueError("invalid CPU page capacity")
        self.host = self.staging = None
        self.versions = [None] * capacity
        self.epoch = uuid4().hex
        if capacity:
            sample = self.kv[:, :, 0]
            self.host = torch.empty((capacity, *sample.shape), dtype=sample.dtype,
                                    device="cpu", pin_memory=sample.is_cuda)
            self.staging = torch.empty_like(sample, memory_format=torch.contiguous_format)
        return dict(epoch=self.epoch, capacity=capacity, page_bytes=self.page_bytes,
                    host_bytes=capacity * self.page_bytes,
                    staging_bytes=self.page_bytes if capacity else 0)

    def handle(self, command):
        _, action, *args = command
        if action == "reset":
            return self.reset(*args)
        if action == "digest":
            page, = args
            return dict(sha256=sha256(self.kv[:, :, page].contiguous().cpu()
                                      .view(torch.uint8).numpy()).hexdigest(), bytes=self.page_bytes)
        epoch, slot, generation, page_hash, page = args
        if epoch != self.epoch or not 0 <= slot < len(self.versions):
            raise ValueError("stale worker epoch or invalid CPU slot")
        if not 0 <= page < self.kv.size(2):
            raise ValueError("invalid GPU page")
        version = (generation, page_hash)
        if action == "restore" and self.versions[slot] != version:
            raise ValueError("CPU slot identity changed")
        if action not in ("store", "restore"):
            raise ValueError("unknown page transfer")
        host, device = self.host[slot], self.kv[:, :, page]
        cuda = device.is_cuda
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)] if cuda else None
        marks = []

        def mark(index):
            if cuda:
                events[index].record()
            marks.append(perf_counter_ns())

        mark(0)
        if action == "store":
            self.staging.copy_(device)
            mark(1)
            host.copy_(self.staging, non_blocking=cuda)
        else:
            self.staging.copy_(host, non_blocking=cuda)
            mark(1)
            device.copy_(self.staging)
        mark(2)
        if cuda:
            events[-1].synchronize()
            first, second = (a.elapsed_time(b) for a, b in zip(events, events[1:]))
        else:
            first, second = ((b - a) / 1e6 for a, b in zip(marks, marks[1:]))
        self.versions[slot] = version
        dma, layout = (second, first) if action == "store" else (first, second)
        return dict(epoch=self.epoch, slot=slot, generation=generation, page_hash=page_hash,
                    page=page, direction="D2H" if action == "store" else "H2D",
                    bytes=self.page_bytes, copy_ms=dma, layout_ms=layout,
                    worker_ms=(perf_counter_ns() - marks[0]) / 1e6)
