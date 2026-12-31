"""Compare the best-validation and final checkpoints against one stored table."""

import argparse
import json
from pathlib import Path


def compare(validation):
    best, last = validation["best"], validation["last"]
    before, after = best["mean_w1"], last["mean_w1"]
    reduction = f"{1 - after / before:.2%}" if before else "undefined"
    print(f"  Pooled W1      {before:.5f} -> {after:.5f}  (reduction: {reduction})")
    print(f"  Position 1 W1  {best['per_position_w1'][1]:.7f} -> {last['per_position_w1'][1]:.7f}")


def table(analysis):
    print("  Checkpoint  Method       Mean W1       Cut  Transient W1  Probe R2    RMS  Pass")
    for checkpoint in ("best", "last"):
        rows = analysis[checkpoint]
        base = rows["rollout"]
        for key, label in (("rollout", "Rollout"), ("tcn", "TCN"), ("tcn_sd5", "TCN + 5 SD")):
            row = rows[key]
            cut = passed = "-"
            if key != "rollout":
                cut = f"{1 - row['mean_w1'] / base['mean_w1']:+.1%}" if base["mean_w1"] else "n/a"
                ok = (
                    row["mean_w1"] <= 0.5 * base["mean_w1"]
                    and row["transient_w1"] <= 0.5 * base["transient_w1"]
                    and row["probe_r2"] >= analysis["stored_r2"] - 0.01
                )
                passed = "yes" if ok else "no"
            print(
                f"  {checkpoint:<10}  {label:<10}  {row['mean_w1']:.5f}  {cut:>8}"
                f"  {row['transient_w1']:>12.5f}  {row['probe_r2']:>8.4f}"
                f"  {row['mse'] ** 0.5:5.2f}  {passed:>4}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--table", action="store_true", help="show Table 1 metrics and paired RMS")
    modes.add_argument("--states", type=Path, help="NPZ with aligned stored, best and last arrays")
    args = parser.parse_args()

    if args.states:
        import numpy as np

        from metrics import gap

        with np.load(args.states, allow_pickle=False) as data:
            if not {"stored", "best", "last"}.issubset(data.files):
                parser.error("Expected arrays named stored, best and last")
            stored = data["stored"]
            results = {key: gap(stored, data[key]) for key in ("best", "last")}
        print(f"{len(stored):,} items (best -> last)")
        compare(results)
        return

    for run in json.loads(Path(__file__).with_name("results.json").read_text()):
        if args.table:
            print(f"Seed {run['seed']} | {run['analysis_items']:,} analysis items")
            table(run["analysis"])
        else:
            print(
                f"Seed {run['seed']} | {run['validation_items']:,} validation items (best -> last)"
            )
            compare(run["validation"])


if __name__ == "__main__":
    main()
