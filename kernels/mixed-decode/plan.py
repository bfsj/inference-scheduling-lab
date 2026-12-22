from statistics import median
import hashlib
import json

BATCHES = (4,)
CONTEXTS = {"near":(900,960,1024,1088), "medium":(256,512,1024,2048), "high":(128,256,512,4096)}
STEPS = 64
SEED = 107
TEST_PAIRS = 8
MAX_TOKENS = 8192
ARMS = ("stock", "dot")
C = 4096

def schedule():
    for i in range(1+TEST_PAIRS):
        keys=tuple(CONTEXTS)
        offset=i%len(keys)
        for k in keys[offset:] + keys[:offset]:
            yield "warm" if i==0 else "test", i, k, ARMS if i%2 else ARMS[::-1]

def key(k,n):
    return f"{k}/{n}"

def fingerprint(data):
    return hashlib.sha256(json.dumps(data,separators=(',', ':')).encode()).hexdigest()
