"""Optional verification against uncompressed Mooncake FAST'25 source files."""
import sys,json,hashlib
from pathlib import Path
from moon_input import load,materialize

def check(path):
    for name,spec in load('traces.json').items():
        source=(path/(name+'_trace.jsonl')).read_bytes()
        assert hashlib.sha256(source).hexdigest()==spec['source_sha256']
        raw=[dict(json.loads(line),id=i+1) for i,line in enumerate(source.splitlines())]
        assert len(raw)==spec['requests']
        raw.sort(key=lambda row:row['timestamp'])
        selected=[r for r in raw if r['timestamp']<=raw[31]['timestamp']]
        assert selected==load(name+'.json')
        cases,audit=materialize(name)
        print(name,len(raw),len(selected),len(cases),
             sum(len(q['token_ids']) for q in cases),sum(r['max_tokens'] for r in cases))

if __name__=='__main__':check(Path(sys.argv[1]))
