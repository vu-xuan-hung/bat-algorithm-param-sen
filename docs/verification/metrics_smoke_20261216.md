# Clustering metrics smoke check, 16 December 2026

[Per-seed scores for all 384 runs](metrics_smoke_20261216.csv) include OFAT and the
A0 × r0 grid. The table uses only OFAT reference rows and K-Means rows, averaged
over seeds 0 and 1. Repeated grid baselines do not add independent observations.

| Dataset | K | Method | SSE ↓ | Silhouette ↑ | Davies–Bouldin ↓ | Mean empty clusters |
|---|---:|---|---:|---:|---:|---:|
| iris | 3 | K-Means | 139.82543 | 0.45938 | 0.83400 | 0 |
| iris | 3 | BA reference | 217.86467 | 0.46595 | 0.67295 | 0 |
| wine | 3 | K-Means | 1277.92849 | 0.28486 | 1.38919 | 0 |
| wine | 3 | BA reference | 2655.87119 | 0.09814 | 0.96334 | 0 |
| rice | 2 | K-Means | 13928.78724 | 0.40996 | 0.95122 | 0 |
| rice | 2 | BA reference | 24918.10624 | 0.34076 | 1.04076 | 0 |
| dry_bean | 7 | K-Means | 48811.95642 | 0.30938 | 1.09930 | 0 |
| dry_bean | 7 | BA reference | 401871.06355 | 0.52359 | 1.02771 | 2 |
| htru2 | 2 | K-Means | 92214.37126 | 0.60111 | 1.05537 | 0 |
| htru2 | 2 | BA reference | 312592.20624 | 0.70925 | 0.37022 | 0 |
| letter_recognition | 26 | K-Means | 121157.83060 | 0.14538 | 1.65802 | 0 |
| letter_recognition | 26 | BA reference | 467399.28485 | 0.03390 | 1.70590 | 14.50000 |
| synthetic | 4 | K-Means | 71.44083 | 0.75638 | 0.34708 | 0 |
| synthetic | 4 | BA reference | 415.57146 | 0.65096 | 0.57173 | 1 |
| example_blobs | 3 | K-Means | 3.21741 | 0.87945 | 0.16646 | 0 |
| example_blobs | 3 | BA reference | 6.13547 | 0.87945 | 0.16646 | 0 |

## How to read these results

- These two seeds check execution and reporting. They cannot establish a ranking.
  Compare SSE within a single dataset. Only SSE guides optimization.
- On Dry Bean the BA reference left one cluster empty on seed 0 and three on seed 1.
  On Letter Recognition it left 17 and 12 empty respectively. Interpret Silhouette
  and DB using the number of occupied clusters. Both scores ignore empty clusters.
- 11 rows have only one occupied cluster. Both scores are undefined and left
  blank for those rows. ARI also stays blank for the unlabeled example CSV.

## Reproduction and checks

Use the [notebook settings](../../notebooks/parameter_sensitivity.ipynb) for both
designs, with z-score preprocessing and all samples. BA uses 12 bats, 24 iterations
and 300 SSE evaluations per run. K-Means uses 10 restarts. Each dataset contributes
28 OFAT rows and 20 grid rows. The CSV identifies each processed matrix by SHA-256.

- For the four [UCI datasets](../../datasets/README.md) and example_blobs, use
  `scripts/run_notebook.py` with the documented CSV paths, K and label columns.
  All four UCI files matched the pinned SHA-256 values.
- For Iris, Wine and Synthetic use the notebook's two experiment specifications with
  the corresponding `datasets` mappings from `configs/default.yaml` in
  `run_experiment`. Synthetic uses data seed 42. The notebook CSV exports of these
  three datasets produced different processed hashes, so the table and CSV use
  the native reruns exclusively.
- Verified run counts, seed pairs, processed hashes, metric means against summary.csv,
  and final BA history values against SSE. Local manifests record the Git HEAD at
  execution time. The metric changes in `3ada000` were present in the working tree
  before the commit. The merge at `5330198` and its parent `8ad32e5` have identical trees.
- Windows, Python 3.14.7, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1,
  pandas 3.1.1, Matplotlib 3.11.2. Notebook execution used sequential Python cells.
  Concurrent jobs share system resources, so runtime comparisons are omitted.
