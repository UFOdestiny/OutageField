"""Configuration selection on the full 2024 temporal development set (Appendix B.3).

Usage: python scripts/select_by_development.py REFERENCE_ROOT CANDIDATE_ROOT [CANDIDATE_ROOT ...]
           [--group validation] [--tolerance 0.005]

Each root holds h48/<group>/metrics.json and h168/<group>/metrics.json from scripts/evaluate_sharded.py run on the
full development set (`evaluate_sharded.py ... validation 48,168` without --development). The reference is the
configuration without first-passage loss (runs/final-nofp/val-full). A candidate is admissible if its WQL and log-WQL
at 48 and 168 hours are within --tolerance (relative) of the first candidate; among admissible candidates the one with
the largest mean relative gain in zero-outage-origin AP over the reference at 48 and 168 hours is selected. Prints
every candidate to stderr and the selected root to stdout.
"""

import argparse
import json
import sys
from pathlib import Path

HOURS = (48, 168)


def scores(root, group):
    """(WQL, log-WQL, zero-outage-origin AP) at each horizon."""
    out = {}
    for h in HOURS:
        m = json.loads((Path(root) / f"h{h}" / group / "metrics.json").read_text())
        out[h] = (m["wql"], m["log_wql"], m["window_event"]["quiet"]["average_precision"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "reference", help="Development results of the configuration without first-passage loss"
    )
    parser.add_argument(
        "candidates", nargs="+", help="Candidate roots; the first sets the count-metric tolerance"
    )
    parser.add_argument("--group", default="validation", help="Evaluation group (default: 2024 temporal)")
    parser.add_argument("--tolerance", type=float, default=0.005, help="Relative WQL/log-WQL tolerance")
    args = parser.parse_args()
    reference = scores(args.reference, args.group)
    first = scores(args.candidates[0], args.group)
    best, best_gain = None, None
    for root in args.candidates:
        m = scores(root, args.group)
        admissible = all(m[h][i] <= first[h][i] * (1 + args.tolerance) for h in HOURS for i in (0, 1))
        gain = sum(m[h][2] / reference[h][2] - 1 for h in HOURS) / len(HOURS)
        print(
            f"{root} {'admissible' if admissible else 'outside tolerance'} AP gain {gain:.5f}",
            file=sys.stderr,
        )
        if admissible and (best is None or gain > best_gain):
            best, best_gain = root, gain
    if best is None:
        raise SystemExit("No admissible candidate")
    print(best)


if __name__ == "__main__":
    main()
