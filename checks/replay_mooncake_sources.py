"""Verify the two archived Mooncake ledgers against pinned upstream JSONL files."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from checks.check_mooncake_trace import check as check_windows
from checks.check_spill_trace import check as check_ledgers
from experiments.mooncake_trace import BASE, SOURCES, pack_source


def main(cache):
    study = Path(__file__).resolve().parents[1] / "results/selective-spill"
    with TemporaryDirectory(prefix="mooncake-ledgers-") as tmp:
        replay = Path(tmp)
        for folder in ("trace", "offline"):
            shutil.copytree(study / folder, replay / folder)
        for name, digest in SOURCES.items():
            filename = f"{name}_trace.jsonl"
            if cache is None:
                with urlopen(f"{BASE}/{filename}", timeout=90) as response:
                    raw = response.read()
            else:
                raw = (cache / filename).read_bytes()
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"unexpected upstream content: {filename}")
            pack_source(raw, replay / "trace" / (filename + ".gz"))
        check_windows(replay / "trace")
        check_ledgers(replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Read both original JSONL files locally")
    main(parser.parse_args().cache)
