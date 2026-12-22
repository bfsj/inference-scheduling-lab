"""Project a completed, audited boundary-input run into two portable CSVs."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

TRACE = "6d3bbeef7800b224de304af4c7d4bc3716d24399847dce199722c919e4dd585a"


def token_hash(tokens):
    return sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def write(folder, name, rows):
    with (folder / name).open("x", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def project(src, out):
    plan = json.loads((src / "plan.json").read_bytes())
    if (plan["effective_sha"] != TRACE or plan["tp"] != 1 or plan["cpu"]
            or plan["inputs"] != "boundary-input" or plan["smoke"]):
        raise ValueError("Expected the full single-GPU boundary-input replay")

    # Retain the local numeric ID only. Exclude warm-ups and post-first-token work.
    cases = [trial["case"] for trial in plan["runs"]]
    emitted, cached = Counter(), Counter()
    prefill, requests = [], []
    with (src / "steps.jsonl").open(encoding="utf-8") as log:
        for step in map(json.loads, log):
            case = step.get("case")
            if case not in cases or step["kind"] != "step":
                continue
            prefix = f"cmpl-{case}-req-"
            if step["preemptions"]:
                raise ValueError("This projection does not model preemption")
            cached.update(step.get("cached", {}))
            z = step["plan"] or {}
            head = z.get("head_id")
            for rid, n in step["work"].items():
                if not rid.startswith(prefix) or emitted[rid]:
                    continue
                prefill.append(dict(
                    case=case, id=int(rid[len(prefix):].split("-")[0]), seq=step["seq"],
                    assigned=n, first_token=int(rid in step["emitted"]), cap=step["cap"],
                    reason=z.get("reason", "native"), decodes=z.get("decodes"),
                    front=int(head == rid), remaining=z.get("remaining") if head == rid else None,
                    grid=z.get("fit_cap"), expected_ms=z.get("expected_ms"),
                    window_ms=z.get("window_ms")))
            emitted.update(step["emitted"])

    for case in cases:
        rows = json.loads((src / f"{case}.json").read_bytes())
        origin = min(r["start"] for r in rows)
        for r in rows:
            i = r["id"]
            prefix = f"cmpl-{case}-req-{i}-"
            rid, = [key for key in emitted if key.startswith(prefix)]
            ids = [token for _, group in r["events"] for token in group]
            if emitted[rid] != len(ids) or len(ids) != r["usage"]["completion_tokens"] or rid not in cached:
                raise ValueError(f"Missing token or cache record in {case}, id={i}")
            requests.append(dict(
                case=case, id=i, prompt=r["input_tokens"], reused=cached[rid], output=len(ids),
                first_sha256=token_hash(ids[:1]), output_sha256=token_hash(ids),
                start_ms=f"{(r['start'] - origin)*1000:.6f}", end_ms=f"{(r['end'] - origin)*1000:.6f}",
                lag_ms=f"{r['lag_ms']:.6f}",
                sse_ms="|".join(f"{t:.6f}" for t, _ in r["events"])))
    out.mkdir(parents=True, exist_ok=False)
    write(out, "requests.csv", requests)
    write(out, "prefill.csv", prefill)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path, help="A new directory")
    args = parser.parse_args()
    project(args.run, args.out)
