"""Pin source text and materialize disjoint Qwen token windows. No model code is executed."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import urllib.request

COMMIT = "b08601e04326c79dfdd32d625aee71d232d685c3"
BASE = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{COMMIT}/wikitext-2-raw-v1"
SOURCES = {
    "train": ("e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7", 64),
    "test": ("5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91", 32),
}
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
WIDTH = 256


def digest(raw):
    return sha256(raw).hexdigest()


def fingerprint(obj):
    return digest(json.dumps(obj, separators=(",",":"), sort_keys=True).encode())


def prepare_text(folder):
    import pyarrow.parquet as pq
    for part,(expected,_) in SOURCES.items():
        path=folder/f"{part}.parquet"
        if not path.exists():
            urllib.request.urlretrieve(f"{BASE}/{part}-00000-of-00001.parquet", path)
        if digest(path.read_bytes())!=expected:
            raise ValueError(f"unexpected {part} parquet digest")
        rows=pq.read_table(path,columns=["text"])["text"].to_pylist()
        raw="\n\n".join(rows).encode("utf8")
        (folder/f"{part}.txt.gz").write_bytes(gzip.compress(raw,mtime=0))
        print(part, len(rows), len(raw), digest(raw))


def ngrams(window):
    return {tuple(window[i:i+32]) for i in range(len(window)-31)}


def prepare_tokens(folder,model):
    import tokenizers
    raw=(model/"tokenizer.json").read_bytes()
    if digest(raw)!=TOKENIZER:
        raise ValueError("wrong tokenizer")
    tok=tokenizers.Tokenizer.from_str(raw.decode("utf8"))
    train=set()
    spec={"commit":COMMIT, "tokenizer":TOKENIZER, "width": WIDTH,
          "tokenizers_version":tokenizers.__version__}
    for part,(source_sha,count) in SOURCES.items():
        text=gzip.decompress((folder/f"{part}.txt.gz").read_bytes())
        ids=tok.encode(text.decode("utf8"),add_special_tokens=False).ids
        stride=len(ids)//count
        assert stride>=WIDTH
        starts=[]
        chosen=[]
        for i in range(count):
            # Start in the middle of each interval. Skip exact 32-token overlaps.
            left=i*stride+(stride-WIDTH)//2
            for j in range(left, (i+1)*stride-WIDTH+1, WIDTH):
                window=ids[j:j+WIDTH]
                seen=ngrams(window)
                if not (train & seen):
                    chosen.append(window)
                    starts.append(j)
                    if part=="train":
                        train.update(seen)
                    break
            else:
                raise ValueError(f"{part} interval {i}: no eligible window")
        spec[part]=dict(parquet_sha256=source_sha,text_sha256=digest(text),length=len(ids),
                        starts=starts,ids_sha256=fingerprint(chosen))
        (folder/f"{part}.ids.json").write_text(json.dumps(chosen), encoding="utf8")
        print(part, len(chosen),len(ids),fingerprint(chosen))
    (folder/"data.json").write_text(json.dumps(spec,indent=2)+"\n",encoding="utf8")


def load(folder,part):
    meta=json.loads((folder/"data.json").read_bytes())
    ids=json.loads((folder/f"{part}.ids.json").read_bytes())
    assert len(ids)==SOURCES[part][1] and all(len(seq)==WIDTH for seq in ids)
    assert meta["commit"]==COMMIT and meta["tokenizer"]==TOKENIZER and meta["width"]==WIDTH
    assert meta[part]["ids_sha256"]==fingerprint(ids)
    return ids


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("path",type=Path)
    ap.add_argument("--model",type=Path,help="tokenize existing text with local Qwen3-4B")
    args=ap.parse_args()
    args.path.mkdir(exist_ok=True,parents=True)
    if args.model:
        prepare_tokens(args.path,args.model)
    else:
        prepare_text(args.path)
