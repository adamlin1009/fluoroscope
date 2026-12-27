"""Prepare or verify the two forms. Later stages require completed offline returns."""

import argparse
import json

from .forms import PRIVATE, archive, select
from .workflow import disposition, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "check", "refer", "seal", "verify"])
    stage = parser.parse_args().stage
    frame, notice = archive()
    cases = select(frame)
    if stage in ("prepare", "check"):
        _, report = prepare(PRIVATE, cases, notice, stage == "prepare")
    else:
        report = disposition(PRIVATE, cases, notice, stage)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
