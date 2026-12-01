"""
02b_first_chart.py — Step 2b: what real Argentines expected vs experts vs reality.

Run from the project folder:  python src/02b_first_chart.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

m = pd.read_csv("data/processed/monthly.csv", parse_dates=["month"])
m = m[m["month"] >= "2022-01-01"]

fig, ax = plt.subplots(figsize=(10, 5.5))
ax.plot(m["month"], m["hh_mean"], color="#1f77b4", lw=2.2, label="Households, mean (UTDT)")
ax.plot(m["month"], m["hh_median"], color="#1f77b4", lw=1.2, alpha=0.6, label="Households, median (UTDT)")
ax.plot(m["month"], m["rem_12m"], color="#ff7f0e", lw=2.2, label="Experts, median (BCRA REM)")
ax.plot(m["month"], m["infl_12m_forward"], color="black", lw=1.6, ls="--", label="What actually happened next 12 months (INDEC)")
ax.plot(m["month"], m["infl_12m_trailing"], color="gray", lw=1, alpha=0.7, label="Last 12 months' inflation (INDEC)")

ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-01"), color="gray", alpha=0.08)
ax.text(pd.Timestamp("2023-01-15"), 15, "Main window (Jan 2023 - Dec 2024)", fontsize=9, color="gray")

ax.set_title("Expected vs actual inflation in Argentina, next 12 months", fontsize=13, loc="left")
ax.set_ylabel("% over the next 12 months")
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9)
fig.text(0.01, 0.01, "Source: UTDT CIF, BCRA REM, INDEC.", fontsize=8, color="gray")

Path("outputs/charts").mkdir(parents=True, exist_ok=True)
fig.savefig("outputs/charts/00_real_data.png", dpi=200, bbox_inches="tight")
print("Saved outputs/charts/00_real_data.png")
