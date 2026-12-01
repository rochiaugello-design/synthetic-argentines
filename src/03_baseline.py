"""
03_baseline.py — Step 2c: how good were households, experts, and the naive rule
"next year = last year" at predicting the inflation that actually happened?

Run from the project folder:  python src/03_baseline.py
Output: outputs/results/baseline.csv

Error = forecast - what actually happened over the next 12 months (in points).
  positive = expected too much inflation, negative = expected too little.
"""
from pathlib import Path
import pandas as pd

m = pd.read_csv("data/processed/monthly.csv", parse_dates=["month"])

FORECASTS = {
    "Households (mean)": "hh_mean",
    "Households (median)": "hh_median",
    "Experts (REM median)": "rem_12m",
    "Naive: last 12 months": "known_12m",  # what was published at fieldwork (t-2 rule)
}
PERIODS = {
    "Main window (Jan 2023 - Dec 2024)": ("2023-01-01", "2024-12-01"),
    "Holdout (2025, realized data so far)": ("2025-01-01", "2025-12-01"),
}

rows = []
for period, (start, end) in PERIODS.items():
    d = m[m["month"].between(start, end)].dropna(subset=["infl_12m_forward"])
    for name, col in FORECASTS.items():
        sub = d.dropna(subset=[col])
        err = sub[col] - sub["infl_12m_forward"]
        rows.append({
            "period": period,
            "forecaster": name,
            "months": len(sub),
            "mean_error": round(err.mean(), 1),          # bias
            "mean_abs_error": round(err.abs().mean(), 1),  # typical size of the miss
            "share_too_high": round((err > 0).mean(), 2),  # share of months over-forecasting
        })

res = pd.DataFrame(rows)
Path("outputs/results").mkdir(parents=True, exist_ok=True)
res.to_csv("outputs/results/baseline.csv", index=False)

for period, g in res.groupby("period", sort=False):
    print(f"\n{period}")
    print(g.drop(columns="period").to_string(index=False))
print("\nSaved outputs/results/baseline.csv")
