# House Prices — Advanced Regression Techniques

Kaggle competition: predict residential home sale prices using 79 explanatory variables.

🔗 [Competition link](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

## Pipeline (`computation.ipynb`)

1. **Load & explore** — `train.csv` info, describe, correlation heatmap
2. **Impute numerics** — fill NaN with column means (train & test)
3. **One-hot encode** — all categorical/string columns → dummy variables
4. **Train** — `RandomForestRegressor` on `log1p(SalePrice)` (matches RMSLE metric)
5. **Predict** — align test columns to training schema, predict, apply `expm1` to reverse log
6. **Submit** — export `submission.csv`

## Results

| Metric                | Score     |
| --------------------- | --------- |
| Kaggle RMSLE          | ~0.154960 |
| Local R² (test split) | ~0.89     |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib seaborn scikit-learn jupyterlab
jupyter lab
```

## Files

| File                   | Description                           |
| ---------------------- | ------------------------------------- |
| `computation.ipynb`    | Full pipeline notebook                |
| `train.csv`            | Training data (1460 rows, 81 columns) |
| `test.csv`             | Test data (1459 rows)                 |
| `submission.csv`       | Kaggle submission file                |
| `data_description.txt` | Feature descriptions                  |
