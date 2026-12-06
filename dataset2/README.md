# Dataset 2 — historical feature engineering and modelling

Dataset 2 adds 20 features to Dataset 1 without changing its eligible users, row order, columns or historical labels. The construction notebook explains the additions; the modelling notebook uses the same seven-candidate validation protocol as the baseline.

## Set up the repository

Place the baseline handoff in `baseline/` and this handoff in its sibling `dataset2/`:

```text
repository/
├── baseline/
│   ├── Dataset 1 - Baseline - Construction.ipynb
│   ├── train.parquet                    # local data, not committed
│   ├── test.parquet                     # local data, not committed
│   ├── example_submission.csv          # local template, not committed
│   ├── dataset1_historical.parquet     # generated locally
│   └── dataset1_prediction.parquet     # generated locally
└── dataset2/
    ├── Dataset 2 - Construction.ipynb
    ├── Dataset 2 - Modelling.ipynb
    ├── README.md
    ├── requirements.txt
    └── .gitignore
```

Use Python 3.12. For example, from `dataset2/`:

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
uv run --no-sync jupyter lab --ServerApp.root_dir=..
```

In Jupyter or VS Code, select the kernel from that environment. Keep each notebook's working directory set to its own folder.

## Run in order

1. Obtain the competition files through your authorized Kaggle access and place them in `baseline/`. Run **Dataset 1 - Baseline - Construction.ipynb** from `baseline/` to generate both Dataset 1 exports. The baseline modelling notebook is not required for this step.
2. In a fresh kernel, run **Dataset 2 - Construction.ipynb** from `dataset2/`. It reads the Dataset 1 exports plus the training and prediction event logs directly from `../baseline/`, and writes `dataset2_historical.parquet` and `dataset2_prediction.parquet` in `dataset2/`. It does not read the submission template or any historical reference files.
3. In another fresh kernel, run **Dataset 2 - Modelling.ipynb** from `dataset2/`. It reads the two Dataset 2 exports and writes `manifest.json`, `comparison.csv`, `validation_matrices.json`, `result.json` and `candidate.joblib` locally. Never load a joblib file from an untrusted source.

If construction changes, rerun it before modelling. If only modelling changes, reuse the existing exports.

## How to read the features and scores

- **Observation and target:** for cutoff `D`, Dataset 2 reads events only in `[D - 10 days, D)`. The historical `y` and its maturity date come from Dataset 1; Dataset 2 never reconstructs the future window. The prediction export has the same ordered predictors but no `y` or `label_end`.
- **Rates:** advertising counts and ads per 100 track starts use the plan recorded on each event, not expected ad exposure. The error denominator counts events with a recorded page other than Cancellation Confirmation. A zero denominator gives a missing rate, not zero; a zero numerator with a positive denominator gives a zero rate.
- **Recency:** no visible event gives 240 hours and sets the inactivity flag. A value of 240 means at least ten days of recency, not an exact time since last use. An event on the left boundary gives 240 hours with the flag unset.
- **Five-day contrast:** recent minus early compares two observed volumes; it is not evidence of a statistically significant trend. Observed platform time is the union of visible first-to-last session spans, clipped to each interval. It includes gaps within spans and is not actual listening or active time.
- **Validation:** seven candidates use disjoint user groups, two validation cutoffs and mature training labels. Feature preprocessing is fitted within each training fold. Choose the model and threshold on validation, then fit the chosen model on development users only. No reserved users are scored; no competition submission or Kaggle score is produced. Validation is not an independent test.

Commit only the two notebooks and the three support files in `dataset2/`. Keep local data and outputs out of Git, and clear the notebooks' cell outputs before sharing. Clear outputs in the baseline notebooks too: they can display individual rows.
