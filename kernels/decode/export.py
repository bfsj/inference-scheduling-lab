"""Project a local gated run to the shareable schema. Keep original logs locally."""
import argparse
from pathlib import Path
import json


def export(source, dest, tag):
    dest.mkdir(exist_ok=True, parents=True)
    read = lambda name: [json.loads(line) for line in (source/name).read_bytes().splitlines()]
    log = read('monitor.jsonl')
    assert log[-1]['phase']=='exit' and log[-1]['rc']==0 and not log[-1]['reason']
    assert all('outside' not in c or not c['outside'] for r in log if r['phase']=='run'
               for c in r['cards'].values())
    start = next(r['t'] for r in log if r['phase']=='baseline')
    with (dest/(tag+'-gpu.jsonl')).open('x',encoding='utf8',newline='\n') as out:
        for r in log:
            if r['phase'] not in ('baseline','run','exit'):
                continue
            card, = r['cards'].values()
            info = dict(t=round(r['t']-start,6), phase=r['phase'], used=card['used'], gpu=card['gpu'],
                        procs=len(card['pid_bytes']), outside=len(card.get('outside',[])))
            if r['phase']=='exit':
                info['rc']=r['rc']
            print(json.dumps(info),file=out)
    with (dest/(tag+'.jsonl')).open('x',encoding='utf8',newline='\n') as out:
        for row in read('data.jsonl'):
            for k in ('start','at','begin','stop'):
                if k in row:
                    row[k]=round(row[k]-start,7)
            print(json.dumps(row),file=out)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('tag',choices=['micro','counter','eager','graph'])
    args=p.parse_args()
    export(args.source,args.dest,args.tag)
