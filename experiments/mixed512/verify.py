"""Recompute the six-pair TP comparison from published request and decision rows."""
import csv
import json
from collections import defaultdict, Counter
from math import ceil, isclose
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
MODES = ('native', 'mixed512', 'balanced')
RATES = (48, 8)


def read(name):
    with (HERE / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def p95(values):
    ordered = sorted(values)
    return ordered[ceil(.95 * len(ordered)) - 1]


def verify():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    requests = defaultdict(list)
    for row in read('requests.csv'):
        requests[row['case']].append(row)
    policy = defaultdict(list)
    for d in read('decisions.csv'):
        policy[d['case']].append(d)
    caps = Counter()
    record = {}
    expected = {f'r{i}-{rate}-{mode}' for i in range(1, 7) for rate in RATES for mode in MODES}
    assert set(requests) == expected
    assert set(policy) == {tag for tag in expected if not tag.endswith('-native')}
    cells = read('cells.csv')
    assert len(cells) == 36 and {c['case'] for c in cells} == expected
    for cell in cells:
        tag = cell['case']
        mode = cell['mode']
        assert tag == f"r{cell['round']}-{cell['rate']}-{mode}"
        rows = requests[tag]
        assert sorted(int(r['id']) for r in rows) == list(range(64))
        assert cell['valid_arrival'] == 'True' and int(cell['complete']) == 64
        assert Counter(r['output_length'] for r in rows) == {'8': 48, '128': 16}
        ttft = p95(float(r['ttft_ms']) for r in rows)
        gap = p95(float(r['max_gap_ms']) for r in rows if r['output_length'] == '128')
        good = sum(float(r['ttft_ms']) <= 250 and float(r['max_gap_ms']) <= 100 for r in rows)
        assert good == int(cell['passed'])
        throughput = good / float(cell['elapsed_s'])
        for metric, val in [('ttft_p95_ms', ttft), ('long_max_gap_p95_ms', gap),
                            ('goodput_rps', throughput)]:
            assert isclose(float(cell[metric]), val, abs_tol=1e-8), (tag, metric)
        long_inputs = [r for r in rows if r['input_length'] == '887']
        assert len(long_inputs) == 8
        for r in long_inputs:
            parts = json.loads(r['prefill_parts'])
            assert sum(parts) + int(r['reused']) == 887
            assert len(parts) == (1 if mode == 'native' else 2)
        decisions = policy.get(tag, [])
        assert len(decisions) == int(cell['mixed'])
        assert len(set(d['seq'] for d in decisions)) == len(decisions)
        for d in decisions:
            cap = int(d['actual_cap'])
            assert cap == {'balanced': 768, 'mixed512': 512}[mode]
            assert int(d['processed']) <= cap
            caps[mode] += 1
        record[tag] = gap, ttft, throughput, good
    assert caps == {'balanced': 1236, 'mixed512': 1245}
    print('requests/s  policy        gap95_ms   ttft95_ms   goodput/s  pass/384')
    for rate in RATES:
        for mode in MODES:
            rows = [record[f'r{i}-{rate}-{mode}'] for i in range(1, 7)]
            gap, ttft, throughput, passed = zip(*rows)
            print(f'{rate:10}  {mode:10}  {median(gap):10.2f} {median(ttft):11.2f}'
                  f' {median(throughput):11.3f} {sum(passed):9d}')
        gaps = [record[f'r{i}-{rate}-balanced'][0] - record[f'r{i}-{rate}-mixed512'][0]
                for i in range(1, 7)]
        assert min(gaps) > 0
        print(f'paired gap delta (balanced - mixed512) {median(gaps):+.2f} ms '
              f'[{min(gaps):+.2f}, {max(gaps):+.2f}]')
    pairs = [r for r in read('by-id.csv') if r['contrast'] == 'balanced-minus-mixed512']
    assert len(pairs) == len({(r['rate'], r['round'], r['id']) for r in pairs}) == 768
    assert all(int(r['cache_delta']) == 0 and r['valid'] == 'True' for r in pairs)
    assert all(r['fork'] == '' or int(r['fork']) > 1 for r in pairs)
    assert sum(r['fork'] == '' for r in pairs) == 603
    print('first token matched 768/768; full output matched 603/768')


if __name__ == '__main__':
    verify()
