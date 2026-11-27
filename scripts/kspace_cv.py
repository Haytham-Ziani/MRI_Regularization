#!/usr/bin/env python3
"""Per-volume k-space cross-validation for the existing BART knee experiment."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

GRID = np.geomspace(0.003, 0.08, 10)
EXCLUDED = "file1000277_slice_021"
TEST = (
    "file1000842_slice_019", "file1001077_slice_017",
    "file1001096_slice_017", "file1001148_slice_016",
    "file1001221_slice_018", "file1002280_slice_017",
    "file1002546_slice_021",
)
FIELDS = ("volume", "split", "lambda", "validation_error", "validation_lines",
          "training_lines", "iterations", "full_nmse", "oracle_lambda",
          "oracle_nmse", "regret", "relative_regret_percent")


def read_cfl(path):
    dims = list(map(int, path.with_suffix(".hdr").read_text().splitlines()[1].split()))
    return np.fromfile(path.with_suffix(".cfl"), np.complex64).reshape(dims, order="F").squeeze()


def write_cfl(path, array):
    array = np.asarray(array, np.complex64)
    path.with_suffix(".hdr").write_text("# Dimensions\n" + " ".join(map(str, array.shape)) + "\n")
    array.ravel(order="F").tofile(path.with_suffix(".cfl"))


def crop(image):
    h, w = image.shape
    return image[(h-320)//2:(h-320)//2+320, (w-320)//2:(w-320)//2+320]


def forward(image, maps):
    coil_images = image[:, :, None] * maps
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(coil_images, axes=(0, 1)),
                    axes=(0, 1), norm="ortho"), axes=(0, 1))


def run_bart(bart, args, log):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               BART_FFTW_THREADS="1")
    with log.open("w") as stream:
        subprocess.run([str(bart), *map(str, args)], check=True,
                       stdout=stream, stderr=stream, env=env)


def assess_forward(bart, image_path, maps_path, image, maps, work):
    """One-time check that NumPy implements BART's actual forward operator."""
    coil_path = work.with_name(work.name + "_forward_coils")
    predicted_path = work.with_name(work.name + "_forward_bart")
    run_bart(bart, ["fmac", image_path, maps_path, coil_path], work.with_name(work.name + "_fmac.log"))
    run_bart(bart, ["fft", "-u", "3", coil_path, predicted_path], work.with_name(work.name + "_fft.log"))
    predicted = read_cfl(predicted_path)
    relative = np.linalg.norm((forward(image, maps) - predicted).ravel()) / np.linalg.norm(predicted.ravel())
    for path in (coil_path, predicted_path):
        path.with_suffix(".hdr").unlink()
        path.with_suffix(".cfl").unlink()
    if relative > 2e-5:
        raise RuntimeError(f"Forward operator disagrees with BART: relative error {relative:.6g}")
    return float(relative)


def save_csv(path, rows, fields):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def load_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bart", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folders = sorted(p for p in args.oracle.iterdir() if p.is_dir() and (p / "summary.json").exists())
    if len(folders) != 17:
        raise RuntimeError(f"Expected 17 original slices; found {len(folders)}")
    folders = [p for p in folders if p.name != EXCLUDED]
    if args.pilot:
        folders = folders[:1]
    else:
        folders.sort(key=lambda p: (p.name not in TEST, p.name))
    meta = {
        "protocol": "One fixed, seeded 90:10 holdout of acquired phase-encoding lines; all 32 ACS lines stay in training.",
        "seed": "SHA256(volume name + '|kspace_cv_20261124') first 8 bytes, little endian",
        "grid": GRID.tolist(), "selection_iterations": 500, "full_iterations": 1000,
        "excluded": EXCLUDED, "held_out_test_volumes": TEST,
        "grid_provenance": "Previously fixed based on the training-oracle study; no reference image used for per-volume selection.",
        "selection": "minimum normalized squared complex prediction error over all coils and held-out lines; ties choose smaller lambda",
    }
    previous_protocol = args.output / "protocol.json"
    if previous_protocol.exists():
        previous_check = json.loads(previous_protocol.read_text()).get("forward_operator_relative_check")
        if previous_check is not None:
            meta["forward_operator_relative_check"] = previous_check
    (args.output / "protocol.json").write_text(json.dumps(meta, indent=2))
    all_rows = []
    all_final = []
    checked_forward = "forward_operator_relative_check" in meta
    for folder in folders:
        volume = folder.name
        output = args.output / volume
        output.mkdir(exist_ok=True)
        kspace = read_cfl(folder / "kspace")
        maps = read_cfl(folder / "maps")
        mask = np.load(folder / "mask.npy")
        h, w, coils = kspace.shape
        assert maps.shape == kspace.shape and mask.shape == (w,)
        acs = np.arange(w//2-16, w//2+16)
        if not np.all(mask[acs]):
            raise RuntimeError(f"ACS not fully acquired: {volume}")
        measured_lines = np.flatnonzero(mask)
        pool = np.setdiff1d(measured_lines, acs)
        n_val = round(0.10 * len(measured_lines))
        if n_val <= 0 or n_val >= len(pool):
            raise RuntimeError(f"Invalid validation size: {volume}")
        seed = int.from_bytes(hashlib.sha256((volume + "|kspace_cv_20261124").encode()).digest()[:8], "little")
        validation = np.sort(np.random.default_rng(seed).choice(pool, n_val, replace=False))
        val_mask = np.zeros(w, bool); val_mask[validation] = True
        train_mask = mask & ~val_mask
        if not np.all(train_mask[acs]) or np.any(train_mask & val_mask) or not np.array_equal(mask, train_mask | val_mask):
            raise RuntimeError(f"Train/validation split invalid: {volume}")
        split_info = {"volume": volume, "seed": seed, "acquired_lines": len(measured_lines),
                      "training_lines": int(train_mask.sum()), "validation_lines": n_val,
                      "acs_lines": acs.tolist(), "validation_line_indices": validation.tolist(),
                      "acquired_line_indices": measured_lines.tolist()}
        (output / "split.json").write_text(json.dumps(split_info, indent=2))
        write_cfl(output / "training_kspace", (kspace * train_mask[None,:,None])[:, :, None, :])
        write_cfl(output / "training_mask", np.broadcast_to(train_mask, (h, w)))
        denom = float(np.sum(np.abs(kspace[:, val_mask, :])**2, dtype=np.float64))
        if denom <= 0:
            raise RuntimeError(f"Zero validation energy: {volume}")
        curve_path = output / "validation_curve.csv"
        existing = {round(float(r["lambda"]), 14): r for r in load_csv(curve_path)} if curve_path.exists() else {}
        rows = list(existing.values())
        def evaluate(lam):
            key = round(float(lam), 14)
            if key in existing:
                return existing[key], False, None
            token = f"{lam:.12g}".replace(".", "p").replace("-", "m")
            image_path = output / f"training_recon_{token}"
            run_bart(args.bart,
                     ["pics", "--fista", "--wavelet", "haar", "-n", "-w", "1",
                      "-s", "0.9", "-i", "500", "-R", f"W:3:0:{lam:.12g}",
                      "-p", output / "training_mask", output / "training_kspace",
                      folder / "maps", image_path],
                     output / f"training_recon_{token}.log")
            image = read_cfl(image_path)
            prediction = forward(image, maps)
            residual = prediction[:, val_mask, :] - kspace[:, val_mask, :]
            value = float(np.sum(np.abs(residual)**2, dtype=np.float64) / denom)
            row = {"volume": volume, "lambda": f"{lam:.17g}", "validation_error": f"{value:.17g}",
                   "iterations": 500}
            error = None
            if not checked_forward:
                # Each worker uses distinct temporary names for a race-free preflight.
                error = assess_forward(args.bart, image_path, folder/"maps", image, maps, output / token)
            image_path.with_suffix(".hdr").unlink(); image_path.with_suffix(".cfl").unlink()
            return row, True, error
        pending = [float(lam) for lam in GRID if round(float(lam), 14) not in existing]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluate, lam) for lam in pending]
            for future in as_completed(futures):
                row, _, error = future.result()
                rows.append(row)
                rows.sort(key=lambda r: float(r["lambda"]))
                save_csv(curve_path, rows, ("volume", "lambda", "validation_error", "iterations"))
                if error is not None:
                    meta["forward_operator_relative_check"] = error
                    (args.output / "protocol.json").write_text(json.dumps(meta, indent=2))
                    checked_forward = True
                print(f"{volume} lambda={float(row['lambda']):.8g} C={float(row['validation_error']):.8g}", flush=True)
        rows = sorted(rows, key=lambda r: float(r["lambda"]))
        best = min(rows, key=lambda r: (float(r["validation_error"]), float(r["lambda"])))
        lam = float(best["lambda"])
        final_path = output / "full_reconstruction"
        if not final_path.with_suffix(".cfl").exists():
            run_bart(args.bart,
                     ["pics", "--fista", "--wavelet", "haar", "-n", "-w", "1",
                      "-s", "0.9", "-i", "1000", "-R", f"W:3:0:{lam:.12g}",
                      "-p", folder / "mask", folder / "kspace", folder / "maps", final_path],
                     output / "full_reconstruction.log")
        image = read_cfl(final_path)
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError("h5py required for final RSS reference NMSE") from exc
        with h5py.File(args.data / f"{volume}.h5") as handle:
            reference = handle["reconstruction_rss"][0]
        scale = float(json.loads((folder / "summary.json").read_text())["scale"])
        nmse = float(np.sum((crop(abs(image)) * scale - reference)**2) / np.sum(reference**2))
        oracle = json.loads((folder / "summary.json").read_text())["winner"]
        regret = nmse - float(oracle["nmse"])
        result = {"volume": volume, "split": "held_out_test" if volume in TEST else "training_pool",
                  "lambda": f"{lam:.17g}", "validation_error": best["validation_error"],
                  "validation_lines": n_val, "training_lines": int(train_mask.sum()),
                  "iterations": 1000, "full_nmse": f"{nmse:.17g}",
                  "oracle_lambda": f"{float(oracle['lam']):.17g}",
                  "oracle_nmse": f"{float(oracle['nmse']):.17g}",
                  "regret": f"{regret:.17g}",
                  "relative_regret_percent": f"{100 * regret/float(oracle['nmse']):.17g}"}
        (output / "result.json").write_text(json.dumps(result, indent=2))
        all_rows.extend(rows); all_final.append(result)
        save_csv(args.output / "validation_curves.csv", all_rows,
                 ("volume", "lambda", "validation_error", "iterations"))
        save_csv(args.output / "per_volume_results.csv", all_final, FIELDS)
        print(f"FINAL {volume} lambda={lam:.8g} NMSE={nmse:.8g}", flush=True)
    if not args.pilot:
        summary = []
        for split in ("training_pool", "held_out_test", "all"):
            subset = [r for r in all_final if split == "all" or r["split"] == split]
            nmse = np.array([float(r["full_nmse"]) for r in subset])
            regret = np.array([float(r["regret"]) for r in subset])
            relative = np.array([float(r["relative_regret_percent"]) for r in subset])
            summary.append({"split": split, "n": len(subset), "mean_nmse": float(nmse.mean()),
                            "mean_regret": float(regret.mean()), "median_regret": float(np.median(regret)),
                            "mean_relative_regret_percent": float(relative.mean())})
        save_csv(args.output / "summary.csv", summary,
                 ("split", "n", "mean_nmse", "mean_regret", "median_regret", "mean_relative_regret_percent"))


if __name__ == "__main__":
    main()
