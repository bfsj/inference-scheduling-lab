"""Four-arm paired GPU replay for bounded trial storage of first-observed prefixes."""

import argparse
import os
from pathlib import Path

from experiments.selective_study import ROOT, run


ARMS = ("selective", "trial", "all", "off")
# A balanced Latin square gives each arm every ordinal position once. The
# first two arms yield the primary early pair, without a second pilot trace.
ORDERS = (("selective", "trial", "off", "all"),
          ("trial", "all", "selective", "off"),
          ("all", "off", "trial", "selective"),
          ("off", "selective", "all", "trial"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=os.environ.get("TRIAL_DATASET", "tickets"),
                        choices=("tickets", "conversation"))
    parser.add_argument("--windows", type=Path, default=ROOT/"results/selective-spill/trace")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--model", type=Path, default=Path(os.environ.get("MODEL", "/data/optics/JD/SN/models/Qwen3-4B")))
    run(parser.parse_args(), arms=ARMS, orders=ORDERS)
