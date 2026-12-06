"""Entrypoint for the Undervisited Radar competition.

For every <id>.in snapshot file in the input directory, writes the
matching <id>.out answer file to the output directory.

Input/output directories come from the MAKEFUN_INPUT_DIR and
MAKEFUN_OUTPUT_DIR environment variables, defaulting to /input and
/output. Pure standard library, deterministic, no network.
"""

import json
import os

from predictor import shortlist


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(output_dir, exist_ok=True)

    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, name[:-3] + ".out")
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = shortlist(snapshot)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
