"""Deterministic input grids for timing."""
import hashlib
import json
import random

BATCHES=(1,4,8,16,32)
LENGTHS=(128,512,2048,4096)
STEPS=128
KV_TOKENS=73728
SEED=9347


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()


def grid(r):
    pairs=[(b,n) for b in BATCHES for n in LENGTHS]
    random.Random(999+r).shuffle(pairs)
    return pairs


def inputs(batch,n,r):
    rng=random.Random(SEED+r*1000000+batch*10000+n)
    return [[rng.randrange(100,15000) for _ in range(n)] for _ in range(batch)]
