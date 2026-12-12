"""Manifests of the 2023 temporal backtest (Appendix D.8), carved out of the ten-weather-year adaptation manifests.

Usage: python scripts/build_backtest_manifests.py [--source datasets/manifests/foundation-v2-wall]
                                                  [--output datasets/manifests/backtest-2023]

The splits keep the 21-day guards of the main protocol:
  train       origins from 2014-01-15 whose target window ends by 2022-07-01 minus 21 days
  validation  2022-07-01 plus 21 days to 2023-01-01 minus 21 days (checkpoint selection, as 2024 is for the 2025 tests)
  test        2023-01-01 plus 21 days to the end of the adaptation pool (2024-01-01)
The disjoint 2014-2021 pretraining pool and its normalizer are copied unchanged, so the pretrained backbone sees no
2022-2023 outage data. Held-out states are absent from the adaptation pool, so the backtest is temporal only.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from outagefield.data.panel import Panel

DATES = dict(
    adaptation_end="2022-07-01",
    validation_start="2022-07-01",
    validation_end="2023-01-01",
    test_start="2023-01-01",
    test_end="2024-01-01",
)
TRAIN_START = "2014-01-15"
COPIED = [
    "normalizer.json",
    "adaptation-extension.json",
    "pretraining-series.parquet",
    "pretraining-series-2018plus.parquet",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--source", default="datasets/manifests/foundation-v2-wall", help="Ten-weather-year manifests"
    )
    parser.add_argument(
        "--output", default="datasets/manifests/backtest-2023", help="Output manifest directory"
    )
    args = parser.parse_args()
    source, output = Path(args.source), Path(args.output)
    if (output / "summary.json").exists():
        raise SystemExit(f"{output} already built")
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads((source / "summary.json").read_text())
    foundation = summary["config"]["foundation"]
    foundation.update(DATES, manifest_dir=str(output))
    summary["backtest"] = dict(source=str(source), dates=DATES, note=__doc__.split("\n\n")[0])
    panel = Panel(summary["config"]["data"]["panel_dir"])
    guard = foundation["near_boundary_purge_days"] * 96
    for name in COPIED:
        shutil.copy2(source / name, output / name)
    shutil.copytree(source / "transfer", output / "transfer", dirs_exist_ok=True)
    bounds = dict(
        train=(panel.index(TRAIN_START), panel.index(DATES["adaptation_end"]) - guard),
        validation=(
            panel.index(DATES["validation_start"]) + guard,
            panel.index(DATES["validation_end"]) - guard,
        ),
        test=(panel.index(DATES["test_start"]) + guard, panel.index(DATES["test_end"])),
    )
    rows = []
    for hours in (48, 168):
        steps = hours * 4
        pool = pd.read_parquet(source / f"h{hours}" / "train.parquet")
        origin = pool.origin.to_numpy()
        folder = output / f"h{hours}"
        folder.mkdir(exist_ok=True)
        for split, (lo, hi) in bounds.items():
            part = pool[(origin >= lo) & (origin + steps <= hi)].reset_index(drop=True)
            part.to_parquet(folder / f"{split}.parquet", index=False)
            if split == "validation":
                rng = np.random.default_rng(42)
                take = np.sort(rng.choice(len(part), min(32768, len(part)), replace=False))
                part.iloc[take].to_parquet(folder / "validation-development.parquet", index=False)
            first, last = (
                pd.Timestamp(panel.times(int(x), 1)[0]) for x in (part.origin.min(), part.origin.max())
            )
            rows.append(
                dict(
                    horizon_hours=hours,
                    split=split,
                    county_windows=len(part),
                    complete_trajectories=int(part.complete_trajectory.sum()),
                    counties=part.county_index.nunique(),
                    origins=part.origin.nunique(),
                    observed_positive_events=int(part.event_positive.sum()),
                    first_origin=str(first),
                    last_origin=str(last),
                )
            )
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(output / "split-summary.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
