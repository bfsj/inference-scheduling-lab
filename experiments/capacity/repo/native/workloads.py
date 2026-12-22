"""Fixed 64 arrivals with token-aligned input-length controls."""
from hashlib import sha256
import json

from replay import TRACE

PROFILES = ("original", "long-input", "finish-input", "boundary-input", "holdout")
EXPANDED = tuple(range(4,64,8))
BOUNDARY = (551,635,887,551,635,551,887,551)


def prepare(profile):
    if profile not in PROFILES:
        raise ValueError("unknown trace transformation")
    if profile == "holdout":
        from pathlib import Path
        return json.loads((Path(__file__).resolve().parents[2]/"holdout.json").read_bytes())
    src = json.loads(TRACE.read_bytes())
    trace = {stage: [{k:r[k] for k in ("id","token_ids","max_tokens")} for r in src[stage]]
             for stage in ("requests","warmup")}
    if profile != "original":
        # Extend the repeated sentence at a token-aligned boundary. Preserve
        # the ticket ID near the beginning and the original final question.
        rows = [r for r in trace["requests"] if len(r["token_ids"])==355]
        if tuple(q["id"] for q in rows)!=EXPANDED:
            raise ValueError("unexpected IDs for the long prompt group")
        for i,q in enumerate(rows):
            ids = q["token_ids"]
            unit = ids[10:24]
            if unit*24!=ids[10:-9]:
                raise ValueError("the source is no longer the repeated 14-token sentence")
            length = {"long-input":887,"finish-input":635,"boundary-input":BOUNDARY[i]}[profile]
            repeats, rest = divmod(length-len(ids),len(unit))
            if rest or repeats < 0:
                raise ValueError("incomplete sentence")
            q["token_ids"] = ids[:-9]+unit*repeats+ids[-9:]
            if len(q["token_ids"])+q["max_tokens"]>1024:
                raise ValueError("context budget")
    return trace


def digest(trace):
    raw = json.dumps(trace,sort_keys=True,separators=(",",":")).encode()
    return sha256(raw).hexdigest()
