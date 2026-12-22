"""Optional host RAM staging on Linux for short GPU admission windows."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp


def digest(source, target=None):
    h = sha256()
    with source.open("rb") as f:
        for block in iter(lambda:f.read(8*1024**2),b""):
            if target is not None:
                target.write(block)
            h.update(block)
    return h.hexdigest()


def stage(model, record):
    files = sorted(model.iterdir())
    if not all(p.is_file() and not p.is_symlink() for p in files):
        raise ValueError("expected a flat, offline checkpoint")
    if shutil.disk_usage("/dev/shm").free < sum(p.stat().st_size for p in files) + 16*1024**3:
        raise EnvironmentError("insufficient spare host shared memory")
    with record.open("x") as manifest:
        target = Path(mkdtemp(prefix="slo-weights-",dir="/dev/shm"))/model.name
        target.mkdir()
        print(target,flush=True)
        checks = {}
        for src in files:
            dst = target/src.name
            with dst.open("xb") as out:
                expected = digest(src,out)
            if expected != digest(dst):
                raise IOError(f"staging mismatch: {src}")
            checks[src.name] = expected
            print(src.name,expected,flush=True)
        json.dump(dict(source=str(model.resolve()),path=str(target),sha256=checks),manifest,indent=2)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("model",type=Path)
    parser.add_argument("manifest",type=Path)
    args = parser.parse_args()
    stage(args.model,args.manifest)
