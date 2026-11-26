#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare the Beam results of two OneRec offline runs within a tolerance.

Reads the per-beam JSON lines printed by
``examples/offline_inference/beam_search/quickstart.py --print-beams N`` from two
logs (for example ModelRunner V1 and V2) and checks that they return nearly the
same beams with nearly the same scores.

Exact equality is not a valid expectation. ``torch.compile`` can select
different kernels, and so a different reduction order, in each fresh compile
cache, for either ModelRunner. Beams near the width-N pruning boundary then swap
in or out and their BF16 scores move by a few ulp. Eager execution gives
identical beams for both runners. The defaults leave margin over the observed
compiled-run differences (126 of 128 shared beams, 0.13 nats on AMD ROCm).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    from tools.ci.check_onerec_accuracy import parse_beams
except ModuleNotFoundError:  # Run as a script from tools/ci.
    from check_onerec_accuracy import parse_beams  # type: ignore[no-redef]


def compare_beams(
    first: list[dict[str, Any]],
    second: list[dict[str, Any]],
    *,
    min_shared: int,
    max_logprob_diff: float,
) -> dict[str, Any]:
    """Return the comparison result and whether it is within tolerance."""
    scores = {tuple(beam["beam_token_ids"]): beam["cumulative_logprob"] for beam in first}
    other = {tuple(beam["beam_token_ids"]): beam["cumulative_logprob"] for beam in second}
    shared = scores.keys() & other.keys()
    diffs = [abs(scores[key] - other[key]) for key in shared]
    max_diff = max(diffs, default=float("inf"))
    failures = []
    if len(first) != len(second):
        failures.append(f"beam counts differ: {len(first)} vs {len(second)}")
    if len(shared) < min_shared:
        failures.append(f"shared beams {len(shared)} < {min_shared}")
    if max_diff > max_logprob_diff:
        failures.append(f"max score difference {max_diff:.4f} > {max_logprob_diff}")
    return {
        "beams": [len(first), len(second)],
        "shared": len(shared),
        "identical": first == second,
        "max_score_diff": max_diff,
        "passed": not failures,
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="quickstart stdout of the first run")
    parser.add_argument("second", type=Path, help="quickstart stdout of the second run")
    parser.add_argument("--min-shared", type=int, default=116)
    parser.add_argument("--max-logprob-diff", type=float, default=0.25)
    args = parser.parse_args()

    beams = [parse_beams(path) for path in (args.first, args.second)]
    if not all(beams):
        print("No beam JSON lines in one of the logs", file=sys.stderr)
        return 1
    result = compare_beams(
        *beams, min_shared=args.min_shared, max_logprob_diff=args.max_logprob_diff
    )
    print(json.dumps({key: value for key, value in result.items() if key != "failures"}))
    for failure in result["failures"]:
        print(f"FAILED: {failure}", file=sys.stderr)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
