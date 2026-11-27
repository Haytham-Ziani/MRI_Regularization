#!/usr/bin/env python3
"""Training-tuned lambda experiment using the completed BART oracle inputs."""

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess

import h5py
import numpy as np


GRID = np.geomspace(0.003, 0.08, 10)
TRAIN_SIZES = (1, 2, 4, 10)


def read_cfl(path: Path):
    dims = list(map(int, path.with_suffix(".hdr").read_text().splitlines()[1].split()))
    return np.fromfile(path.with_suffix(".cfl"), np.complex64).reshape(dims, order="F").squeeze()


def crop(image):
    h, w = image.shape
    return image[(h - 320) // 2:(h - 320) // 2 + 320,
                 (w - 320) // 2:(w - 320) // 2 + 320]


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows, fields):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def evaluate(task):
    bart, oracle_results, data, recon_dir, volume, lam, iterations, phase = task
    source = oracle_results / volume
    # Keep decimal points out of the BART basename. pathlib treats the part
    # after the last decimal point as a suffix when locating .hdr/.cfl files.
    lambda_token = f"{lam:.12g}".replace(".", "p").replace("-", "m")
    destination = recon_dir / f"{phase}_{volume}_lambda_{lambda_token}"
    log_path = Path(str(destination) + ".log")
    command = [
        str(bart), "pics", "--fista", "--wavelet", "haar", "-n", "-w", "1",
        "-s", "0.9", "-i", str(iterations), "-R", f"W:3:0:{lam:.12g}",
        "-p", str(source / "mask"), str(source / "kspace"), str(source / "maps"),
        str(destination),
    ]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", BART_FFTW_THREADS="1")
    with log_path.open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=log, env=env)
    image = read_cfl(destination)
    info = json.loads((source / "summary.json").read_text())
    scale = float(info["scale"])
    with h5py.File(data / f"{volume}.h5") as handle:
        reference = handle["reconstruction_rss"][0]
    nmse = float(np.sum((crop(abs(image)) * scale - reference) ** 2) / np.sum(reference ** 2))
    destination.with_suffix(".cfl").unlink()
    destination.with_suffix(".hdr").unlink()
    return {"phase": phase, "volume": volume, "lambda": f"{lam:.17g}",
            "iterations": iterations, "nmse": f"{nmse:.17g}", "log": log_path.name}


def run_tasks(tasks, output_csv, workers):
    fields = ["phase", "volume", "lambda", "iterations", "nmse", "log"]
    rows = read_rows(output_csv)
    completed = {(r["phase"], r["volume"], round(float(r["lambda"]), 14), int(r["iterations"])) for r in rows}
    pending = [t for t in tasks if (t[-1], t[4], round(float(t[5]), 14), int(t[6])) not in completed]
    print(f"{output_csv.name}: {len(rows)} complete, {len(pending)} pending", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(evaluate, task) for task in pending]
        for number, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            rows.sort(key=lambda r: (r["volume"], float(r["lambda"])))
            write_rows(output_csv, rows, fields)
            print(f"[{number}/{len(pending)}] {row['volume']} lambda={float(row['lambda']):.8g} "
                  f"NMSE={float(row['nmse']):.8g}", flush=True)
    return rows


def select_lambdas(train_rows, volumes, output):
    lookup = {(r["volume"], round(float(r["lambda"]), 14)): float(r["nmse"]) for r in train_rows}
    rows = []
    curves = []
    for size in TRAIN_SIZES:
        subset = volumes[:size]
        means = []
        for lam in GRID:
            values = [lookup[(v, round(float(lam), 14))] for v in subset]
            mean = float(np.mean(values))
            means.append(mean)
            curves.append({"training_size": size, "lambda": f"{lam:.17g}", "mean_training_nmse": f"{mean:.17g}"})
        index = int(np.argmin(means))
        rows.append({"training_size": size, "selected_lambda": f"{GRID[index]:.17g}",
                     "mean_training_nmse_500": f"{means[index]:.17g}"})
    write_rows(output / "training_mean_curves.csv", curves,
               ["training_size", "lambda", "mean_training_nmse"])
    write_rows(output / "selected_lambdas.csv", rows,
               ["training_size", "selected_lambda", "mean_training_nmse_500"])
    return rows


def summarize_test(test_rows, selected, test_volumes, oracle_results, output):
    lookup = {(r["volume"], round(float(r["lambda"]), 14)): float(r["nmse"]) for r in test_rows}
    detail = []
    summary = []
    for selection in selected:
        size = int(selection["training_size"])
        lam = float(selection["selected_lambda"])
        regrets = []
        test_values = []
        oracle_values = []
        for volume in test_volumes:
            info = json.loads((oracle_results / volume / "summary.json").read_text())
            oracle_nmse = float(info["winner"]["nmse"])
            oracle_lam = float(info["winner"]["lam"])
            test_nmse = lookup[(volume, round(lam, 14))]
            regret = test_nmse - oracle_nmse
            regrets.append(regret); test_values.append(test_nmse); oracle_values.append(oracle_nmse)
            detail.append({"training_size": size, "selected_lambda": f"{lam:.17g}",
                           "test_volume": volume, "test_nmse_1000": f"{test_nmse:.17g}",
                           "oracle_lambda": f"{oracle_lam:.17g}", "oracle_nmse_1000": f"{oracle_nmse:.17g}",
                           "absolute_regret": f"{regret:.17g}",
                           "relative_regret_percent": f"{100 * regret / oracle_nmse:.17g}"})
        summary.append({"training_size": size, "selected_lambda": f"{lam:.17g}",
                        "mean_test_nmse_1000": f"{np.mean(test_values):.17g}",
                        "mean_oracle_nmse_1000": f"{np.mean(oracle_values):.17g}",
                        "mean_absolute_regret": f"{np.mean(regrets):.17g}",
                        "median_absolute_regret": f"{np.median(regrets):.17g}",
                        "sd_absolute_regret": f"{np.std(regrets, ddof=1):.17g}",
                        "mean_relative_regret_percent": f"{np.mean(np.array(regrets)/np.array(oracle_values))*100:.17g}"})
    write_rows(output / "test_per_volume_results.csv", detail,
               ["training_size", "selected_lambda", "test_volume", "test_nmse_1000", "oracle_lambda",
                "oracle_nmse_1000", "absolute_regret", "relative_regret_percent"])
    write_rows(output / "test_summary.csv", summary,
               ["training_size", "selected_lambda", "mean_test_nmse_1000", "mean_oracle_nmse_1000",
                "mean_absolute_regret", "median_absolute_regret", "sd_absolute_regret",
                "mean_relative_regret_percent"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bart", type=Path, required=True)
    parser.add_argument("--oracle-results", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    recon_dir = args.output / "temporary_reconstructions"
    recon_dir.mkdir(exist_ok=True)
    volumes = sorted(p.name for p in args.oracle_results.iterdir() if p.is_dir() and (p / "summary.json").exists())
    if len(volumes) != 17:
        raise RuntimeError(f"Expected 17 volumes, found {len(volumes)}")
    train_volumes, test_volumes = volumes[:10], volumes[10:]
    (args.output / "protocol.json").write_text(json.dumps({
        "grid": GRID.tolist(), "training_iterations": 500, "test_iterations": 1000,
        "training_sizes": TRAIN_SIZES, "train_volumes": train_volumes, "test_volumes": test_volumes,
        "grid_design_note": "Grid endpoints chosen from training volumes 1-10 excluding file1000277_slice_021 oracle as an outlier; the volume remains in N=10 tuning.",
    }, indent=2))
    train_tasks = [(args.bart, args.oracle_results, args.data, recon_dir, v, float(lam), 500, "train")
                   for v in train_volumes for lam in GRID]
    train_rows = run_tasks(train_tasks, args.output / "training_grid_results.csv", args.workers)
    selected = select_lambdas(train_rows, train_volumes, args.output)
    unique_lambdas = sorted({float(r["selected_lambda"]) for r in selected})
    test_tasks = [(args.bart, args.oracle_results, args.data, recon_dir, v, lam, 1000, "test")
                  for v in test_volumes for lam in unique_lambdas]
    test_rows = run_tasks(test_tasks, args.output / "test_reconstruction_results.csv", args.workers)
    summarize_test(test_rows, selected, test_volumes, args.oracle_results, args.output)
    print("Experiment complete.", flush=True)


if __name__ == "__main__":
    main()
