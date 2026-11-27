# Selecting Wavelet Regularization for Undersampled Multi-Coil Knee MRI

A retrospective pilot comparing reference-guided oracle selection, training-tuned fixed regularization, and per-slice k-space cross-validation for wavelet-regularized SENSE reconstruction. The main analysis includes 16 central slices; seven are held out for the fixed-parameter comparison.

## Repository contents

- `scripts/oracle_run.py`: prepares per-slice data and runs the adaptive oracle search.
- `scripts/run_training_tuned_lambda.py`: nested fixed-parameter tuning and held-out evaluation.
- `scripts/run_nine_volume_excluding_outlier.py`: revised nine-slice tuning, excluding file1000277 slice 021; imports the preceding script.
- `scripts/kspace_cv.py`: within-slice held-out k-space validation and full-data refit.
- `results/`: saved numerical summaries and curves. `oracle_summary.csv` includes the original 17-slice run; the main comparison excludes the designated slice.
- `protocol/`: recorded CV settings and line-split assignments.

## Requirements and inputs

Python 3, NumPy, h5py, and the Berkeley Advanced Reconstruction Toolbox (BART). The recorded BART build is commit `731bfd3ec4f09ffa59b497ded1274a2c0357c8af`, with a local OpenBLAS-header compatibility modification. Install the Python packages with `python -m pip install -r requirements.txt`; install BART separately and provide its executable to each script. These archived research scripts are not a turnkey reproduction environment, and exact package versions were not recorded here.

Obtain fastMRI multi-coil knee data separately under its applicable access terms. Raw H5 files, large BART CFL arrays, and reconstructed images are not included. The fixed and CV scripts depend on the data and intermediate files produced by earlier experiments; inspect each script's arguments and expected file layout before running. Some historical result paths or files may need to be adapted to your machine.

## Workflow

Run `python scripts/oracle_run.py --help`, then the fixed-tuning and CV scripts with `--help` to inspect their required paths. The oracle script uses 20 coarse candidates at 100 iterations, 10 refined candidates at 200, five at 400, and three at 1,000, plus the zero-weight run at 1,000. Fixed tuning and CV use 500 iterations for selection and 1,000 for final reconstructions. The nine-slice rerun requires the earlier fixed-tuning output through `--original-results`.

CV retains all calibration lines and holds out approximately 10% of acquired lines outside the calibration region. It selects independently per slice; the nine-versus-seven volume split pertains to fixed tuning and the matched comparison.

The saved unregularized baseline requires further numerical investigation, and the results are not a clinical validation. See the report for exclusions, selection-grid dependence, solver budgets, and further limitations.

## Attribution

The raw data originate from fastMRI; reconstruction uses BART. Cite the fastMRI dataset, BART, ESPIRiT, SENSE, FISTA, and sparse MRI publications as appropriate. AI assistance was used to support explanation, programming, analysis, and report preparation; the project author is responsible for reviewing and verifying the work.
