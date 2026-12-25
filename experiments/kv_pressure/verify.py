"""Audit vLLM request counters, preemption events and repeated logical positions."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

from kv_audit import client, metric, read
from kv_rules import ARMS, BLOCKS, PAGE, REPS, SCENES, cases, duplicate

HERE = Path(__file__).resolve().parent
ARMS_ALL = ('native', *ARMS)
INPUTS = cases()
RESULTS = {  # preemptions, repeated positions, passed, identical to native
    'native':    (12, None, 60, 80),
    'observe':   (12, 8743, 60, 80),
    'watermark': (8, 5734, 56, 69),
    'admit':     (8, 5735, 60, 71),
    'cost':      (12, 4296, 60, 60),
    'both':      (8, 2560, 60, 55),
}


def keys():
    for scene in SCENES:
        for rep in range(1, REPS+1):
            for arm in ARMS_ALL:
                yield f'r{rep}-{arm}-{scene}', arm, scene


def request_id(rid):
    return int(re.search(r'-n([0-9]+)-x', rid).group(1))


def pack(root, output):
    """Keep only window-relative statistics, token digests and logical ranges."""
    cfg = read(root/'plan.json')
    assert (cfg['scenes'], cfg['reps'], cfg['block_size'], cfg['blocks']) == (
        INPUTS, REPS, PAGE, BLOCKS)
    spans = defaultdict(list)
    victims = defaultdict(list)
    with (root/'custom/steps.jsonl').open(encoding='utf8') as f:
        for line in f:
            frame = json.loads(line)
            label = frame['label']
            if label.startswith('warm-'):
                continue
            assert sorted(z['id'] for z in frame['preemptions']) == frame['preempted']
            victims[label].extend(request_id(rid) for rid in frame['preempted'])
            for rid, obj in frame['scheduled'].items():
                start = obj['start']
                stop = start + obj['count']
                blocks = spans[label, request_id(rid)]
                # Merge contiguous forward steps only. A restart begins a new run.
                if blocks and blocks[-1][1] == start:
                    blocks[-1][1] = stop
                else:
                    blocks.append([start, stop])
    rows = []
    for label, arm, scene in keys():
        server = 'native' if arm == 'native' else 'custom'
        doc = read(root/server/(label+'.json'))
        records = client(doc['rows'], INPUTS[scene])
        for rid, user in records.items():
            ids = json.dumps(user['tokens'], separators=(',', ':')).encode()
            rows.append(dict(
                label=label, id=rid, prompt=user['input'], generated=user['output'],
                ttft_ms=user['ttft'], max_gap_ms=user['gap'], e2e_ms=user['e2e'],
                output_sha256=hashlib.sha256(ids).hexdigest(),
                ranges=json.dumps(spans[label, rid], separators=(',', ':')),
                evicted='' if arm == 'native' else victims[label].count(rid),
                counter=metric(doc, 'vllm:num_preemptions_total'),
                hist_sum=metric(doc, 'vllm:request_num_preemptions_sum'),
                hist_count=metric(doc, 'vllm:request_num_preemptions_count')))
    with output.open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def check(path, archived=True):
    windows = defaultdict(dict)
    with path.open(encoding='utf8', newline='') as f:
        for row in csv.DictReader(f):
            win = windows[row['label']]
            rid = int(row['id'])
            assert rid not in win
            win[rid] = row
    assert set(windows) == {k for k, _, _ in keys()}
    totals = {arm: [0, 0, 0, 0] for arm in ARMS_ALL}
    count = 0
    for label, arm, scene in keys():
        batch = windows[label]
        plan = INPUTS[scene]
        assert set(batch) == {q['id'] for q in plan}
        snapshots = {(int(x['counter']), int(x['hist_sum']), int(x['hist_count']))
                     for x in batch.values()}
        (counter, preemptions, n), = snapshots
        assert counter == preemptions and n == len(batch)
        if arm != 'native':
            assert sum(int(x['evicted']) for x in batch.values()) == preemptions
        total = totals[arm]
        total[0] += preemptions
        for q in plan:
            rid = q['id']
            row = batch[rid]
            count += 1
            size = int(row['prompt'])
            out = int(row['generated'])
            assert size == len(q['token_ids']) and out == q['max_tokens']
            intervals = json.loads(row['ranges'])
            if arm == 'native':
                assert not intervals and not row['evicted']
            else:
                high = 0
                for start, stop in intervals:
                    assert 0 <= start < stop
                    repeated, high = duplicate(high, start, stop-start)
                    total[1] += repeated
                assert high >= size + out - 1
            ttft, gap = float(row['ttft_ms']), float(row['max_gap_ms'])
            assert 0 <= ttft <= float(row['e2e_ms']) and gap >= 0
            total[2] += int(ttft <= 250 and gap <= 100)
            digest = row['output_sha256']
            assert re.fullmatch('[a-f0-9]{64}', digest)
            ref = windows[label.replace('-'+arm+'-', '-native-')][rid]
            total[3] += int(digest == ref['output_sha256'])
    totals['native'][1] = None
    print(len(windows), 'windows,', count, 'requests')
    print('strategy    preemptions repeated SLO exact')
    for arm, values in totals.items():
        print(f'{arm:11}', *values)
        if archived:
            assert tuple(values) == RESULTS[arm]
    baseline = totals['observe'][1]
    if baseline:
        print(f"Repeated positions vs observe: {(totals['both'][1]/baseline-1)*100:+.2f}%")


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    p = argparse.ArgumentParser()
    p.add_argument('--pack', type=Path, help='local GPU run directory')
    p.add_argument('--out', type=Path, help='new output CSV when using --pack')
    args = p.parse_args()
    if args.pack:
        target = args.out or args.pack/'positions.csv'
        pack(args.pack, target)
        check(target, archived=False)
    else:
        check(HERE/'evidence'/'positions.csv')
