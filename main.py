#!/usr/bin/env python3
"""Undervisited Radar entry: rank the next Roblox breakout.

For every snapshot file in the input directory this program writes
one answer file to the output directory: the ranked shortlist of
game ids most likely to break out (see predictor.py for how the
ranking is computed), as {"ranked": [...]}.

Input and output locations follow the harness convention: the
MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR environment variables when
set, otherwise /input and /output. Files are processed in sorted
order and the program writes nothing else, so two runs over the
same snapshot produce identical bytes.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predictor import shortlist

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")


def answer_file(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    ranked = shortlist(snapshot["games"])
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": ranked}) + "\n")


def run():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in sorted(os.listdir(INPUT_DIR)):
        if name.endswith(".in"):
            answer_file(
                os.path.join(INPUT_DIR, name),
                os.path.join(OUTPUT_DIR, name[:-3] + ".out"),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
