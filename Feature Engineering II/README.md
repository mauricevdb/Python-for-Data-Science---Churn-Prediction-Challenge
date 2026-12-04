# Dataset 3 — Session rhythm

Dataset 3 keeps Dataset 2 and adds three predictors about gaps between documented session starts. It uses 46 predictors in all. Only aggregate validation results are shared.

## Run locally

Place this folder at `dataset3/`, next to `baseline/` and `dataset2/` in the same repository. Use Python 3.12. Install `requirements.txt` in a virtual environment and select its Python kernel in JupyterLab or VS Code. Use `dataset3/` as the working directory for both notebooks.

1. Get `train.parquet`, `test.parquet` and `example_submission.csv` through your authorized competition access and put them in `baseline/`. Run the baseline **construction** notebook first, then Dataset 2 **construction**. This produces `dataset2_historical.parquet` and `dataset2_prediction.parquet` in `dataset2/`.
2. In a fresh kernel, run **Dataset 3 - Construction.ipynb**. It reads the Dataset 2 exports and the event logs from `baseline/`, and saves `dataset3_historical.parquet` and `dataset3_prediction.parquet` locally.
3. In a fresh kernel, run **Dataset 3 - Modelling.ipynb**. It compares seven models on the same user and date splits as Dataset 2. It does not evaluate reserved users, refit a final model or create a submission.

Keep competition files, generated tables, caches and model artifacts out of Git. Clear notebook outputs before sharing.
