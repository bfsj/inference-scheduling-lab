"""Recompute client-visible metrics and verify the recorded monitoring interval."""
import argparse
from report import report, token_ids
import json
from pathlib import Path
from statistics import median


def audit(root):
    if not __debug__:
        raise RuntimeError("Run without -O for evidence checks")
    samples = [json.loads(line) for line in root.with_suffix(".jsonl").read_bytes().splitlines()]
    baseline = [x for x in samples if x["phase"]=="baseline"]
    run = [x for x in samples if x["phase"]=="run"]
    assert samples[-1]['phase']=='end'
    assert len({x['gpu'] for x in samples})==1
    last_bad = max((i for i,x in enumerate(baseline) if x['external'] or x['util'] != 0 or x['used_bytes'] >= 1024**3),default=-1)
    clean = baseline[last_bad+1:]
    assert len(clean)>1 and clean[-1]['t'] - clean[0]['t'] >= 15
    assert not any(x["external"] for x in run+[samples[-1]])
    assert not samples[-1]["processes"]
    for p in root.glob('*.json'):
        if p.name.startswith(('plan','audit','summary')):continue
        rows=json.loads(p.read_bytes())
        if not isinstance(rows,list) or not rows or 'start' not in rows[0]:continue
        for r in rows:
            assert run[0]['t']<=r['start']<=r['end']<=samples[-1]['t']
    gaps=[b['t']-a['t'] for a,b in zip(run,run[1:])]
    return dict(gpu=samples[0]['gpu'],device=samples[0]['device'],baseline_samples=len(baseline),clean_s=round(clean[-1]['t']-clean[0]['t'],2),
        run_samples=len(run),start=samples[0]['utc'],end=samples[-1]['utc'],duration_s=round(samples[-1]['t']-samples[0]['t'],2),
        interval_ms=round(median(gaps)*1000,1),max_interval_ms=round(max(gaps)*1000,1),
        peak_gpu_mem_MiB=round(max(x['used_bytes'] for x in run)/2**20,1),pids=sorted({pid for x in run for pid in x['processes']}),foreign_samples=sum(bool(x['external']) for x in run))

def analyze(root):
    check = audit(root)
    stats = report(root, sse=True)
    for rate, group in stats.items():
        for i, pair in enumerate(group["pairs"]):
            a,b = [json.loads((root/f"{2*i+j}-{rate}.json").read_bytes()) for j in (0,1)]
            forks = {}
            for x,y in zip(a,b):
                for pos,(u,v) in enumerate(zip(token_ids(x),token_ids(y)),1):
                    if u!=v:
                        forks[str(x["id"])]=pos
                        break
            pair["first_mismatch_token_1based"] = forks
            if len(forks)+pair["identical_sequences"]!=64:
                raise ValueError("Output counts disagree")
    return dict(monitor=check, rates=stats)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    result = json.dumps(analyze(args.root),indent=2)
    if args.check:
        if json.loads(result) != json.loads((args.root.parent/"client-report.json").read_bytes()):
            raise SystemExit("Client report differs")
        print("OK logged times, GPU admission, all 18 replay cells and paired output checks")
    else:
        print(result)
