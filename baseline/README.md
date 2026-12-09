# Dataset 1 — Baseline

Two notebooks, one dataset. Run them in order; files on disk connect them. No shared Jupyter state is required.

## Setup

Use Python 3.12. From this folder, install `requirements.txt` in your environment. For example, with uv:

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
uv run --no-sync jupyter lab
```

In Jupyter select the Python kernel from that environment. Keep the notebook working directory set to this folder. Alternatively use VS Code and select the same environment.

## Local input data

Obtain the competition files through your authorized Kaggle access and place `train.parquet`, `test.parquet` and `example_submission.csv` beside these notebooks. They are deliberately excluded from Git. Never publish competition data without checking the rules.

## Run

1. Open **Dataset 1 - Baseline - Construction.ipynb**. Restart the kernel and run all cells. This explains the observation unit, ten-day windows, eligibility, target and aggregates. It writes `dataset1_historical.parquet` and `dataset1_prediction.parquet` here.
2. Open **Dataset 1 - Baseline - Modelling.ipynb** in a fresh kernel and run all cells. It reads those exact exports, compares seven models with the same user/time validation protocol, selects the model and threshold on validation, and saves the development-fitted candidate.

If construction is edited, run both steps again. If only modelling is edited, reuse the existing exports. Never regenerate these notebooks from historical references. There is intentionally no `run.py` in this handoff.

## Evaluation scope

Users are disjoint between training, validation and the reserved local test group. Training labels must be mature at each prediction date. Preprocessing is learned within each fit; the threshold is chosen on the two validation dates. This stage does **not** evaluate reserved users, refit on all historical users, generate a competition submission or report a Kaggle score. The historically consulted local test would not become independent again by rerunning it.

`comparison.csv`, `validation_matrices.json`, `result.json` and `candidate.joblib` are generated locally and excluded from Git. Never load a joblib file from an untrusted source.

## Collaboration

Commit the two notebooks, this README, `requirements.txt` and `.gitignore`. Clear outputs before sharing notebooks because construction displays individual rows. Each teammate recreates the exports locally. Pull before editing, avoid editing the same notebook concurrently, and review the diff before committing. These notebooks preserve the student's edited narrative; only the handoff paths and unused internal reference have been adjusted.
