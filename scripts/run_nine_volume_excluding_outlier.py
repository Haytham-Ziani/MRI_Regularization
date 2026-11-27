#!/usr/bin/env python3
"""Retune on nine volumes after fully excluding the oracle-lambda outlier."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from run_training_tuned_lambda import evaluate, run_tasks, summarize_test, write_rows


OUTLIER = "file1000277_slice_021"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bart", type=Path, required=True)
    parser.add_argument("--oracle-results", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--original-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    recon_dir = args.output / "temporary_reconstructions"
    recon_dir.mkdir(exist_ok=True)

    with (args.original_results / "training_grid_results.csv").open(newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    retained = [r for r in source_rows if r["volume"] != OUTLIER]
    volumes = sorted({r["volume"] for r in retained})
    if len(volumes) != 9:
        raise RuntimeError(f"Expected 9 retained training volumes, found {len(volumes)}")

    lambdas = sorted({float(r["lambda"]) for r in retained})
    curve = []
    for lam in lambdas:
        values = [float(r["nmse"]) for r in retained if np.isclose(float(r["lambda"]), lam, rtol=0, atol=1e-14)]
        if len(values) != 9:
            raise RuntimeError(f"Expected 9 scores at lambda {lam}, found {len(values)}")
        curve.append({"training_size": 9, "lambda": f"{lam:.17g}",
                      "mean_training_nmse_500": f"{np.mean(values):.17g}"})
    winner = min(curve, key=lambda row: float(row["mean_training_nmse_500"]))
    selected = [{"training_size": 9, "selected_lambda": winner["lambda"],
                 "mean_training_nmse_500": winner["mean_training_nmse_500"]}]
    write_rows(args.output / "nine_volume_training_curve.csv", curve,
               ["training_size", "lambda", "mean_training_nmse_500"])
    write_rows(args.output / "selected_lambda.csv", selected,
               ["training_size", "selected_lambda", "mean_training_nmse_500"])

    all_volumes = sorted(p.name for p in args.oracle_results.iterdir()
                         if p.is_dir() and (p / "summary.json").exists())
    test_volumes = all_volumes[10:]
    if OUTLIER in test_volumes or len(test_volumes) != 7:
        raise RuntimeError("Unexpected held-out split")
    lam = float(winner["lambda"])
    tasks = [(args.bart, args.oracle_results, args.data, recon_dir, v, lam, 1000, "test9")
             for v in test_volumes]
    test_rows = run_tasks(tasks, args.output / "test_reconstruction_results.csv", args.workers)
    summarize_test(test_rows, selected, test_volumes, args.oracle_results, args.output)
    (args.output / "protocol.json").write_text(json.dumps({
        "excluded_volume": OUTLIER,
        "retained_training_volumes": volumes,
        "test_volumes": test_volumes,
        "grid": lambdas,
        "training_iterations": 500,
        "test_iterations": 1000,
        "selected_lambda": lam,
        "selection_rule": "Lowest equal-volume mean NMSE across the nine retained training volumes.",
    }, indent=2))
    print(f"Selected lambda={lam:.12g}; nine-volume experiment complete.", flush=True)


if __name__ == "__main__":
    main()
