"""
02_clean.py — build data/processed/monthly.csv: one row per month, everything in percent.

Run from the project folder:  python src/02_clean.py

Inputs (data/raw/):
  indec_cpi.csv       INDEC national CPI index (Dec 2016 = 100)
  utdt_datosgob.csv   UTDT national 12-month expectations (median, mean)
  utdt_manual.csv     UTDT expectations by region and income, Jan 2023 - Dec 2024
  bcra_rem.csv        BCRA REM experts' median 12-month forecast
"""
import pandas as pd

RAW = "data/raw/"
OUT = "data/processed/monthly.csv"

# ---------------------------------------------------------------- 1. CPI
cpi = pd.read_csv(RAW + "indec_cpi.csv", parse_dates=["indice_tiempo"])
cpi = cpi.rename(columns={"indice_tiempo": "month", "ipc_nivel_general_nacional": "cpi_index"})
cpi = cpi.sort_values("month").set_index("month")
idx = cpi["cpi_index"]

cpi["infl_m"] = (idx / idx.shift(1) - 1) * 100              # inflation in that month
cpi["infl_12m_trailing"] = (idx / idx.shift(12) - 1) * 100  # previous 12 months
cpi["infl_12m_forward"] = (idx.shift(-12) / idx - 1) * 100  # what actually happened next

# Information set (Step 1d): UTDT fieldwork is ~2nd-12th of the month and INDEC
# publishes mid-month, so at survey month t the latest published CPI is month t-2.
cpi["known_m"] = cpi["infl_m"].shift(2)
cpi["known_12m"] = cpi["infl_12m_trailing"].shift(2)

# ---------------------------------------------------------------- 2. UTDT national
nat = pd.read_csv(RAW + "utdt_datosgob.csv", parse_dates=["indice_tiempo"])
nat = nat.rename(columns={
    "indice_tiempo": "month",
    "expectativa_inflacion_mediana": "hh_median",
    "expectativa_inflacion_promedio": "hh_mean",
})

# Fix: in the government file, median and mean are swapped for Nov 2022 - Mar 2023
# (confirmed with the January 2023 UTDT report: mean 70.2, median 70).
swapped = nat["month"].between("2022-11-01", "2023-03-01")
nat.loc[swapped, ["hh_median", "hh_mean"]] = nat.loc[swapped, ["hh_mean", "hh_median"]].values

# ---------------------------------------------------------------- 3. UTDT by region / income
grp = pd.read_csv(RAW + "utdt_manual.csv", parse_dates=["survey_month"])
grp = grp.rename(columns={
    "survey_month": "month",
    "caba_mean": "hh_caba", "gba_mean": "hh_gba", "interior_mean": "hh_interior",
    "low_income_mean": "hh_low", "high_income_mean": "hh_high",
})
grp = grp[["month", "hh_caba", "hh_gba", "hh_interior", "hh_low", "hh_high", "income_source"]]

# ---------------------------------------------------------------- 4. BCRA REM (experts)
rem = pd.read_csv(RAW + "bcra_rem.csv", parse_dates=["Fecha"])
# REM dated end of month t is published early t+1, before UTDT fieldwork -> match to t+1
rem["month"] = rem["Fecha"] + pd.offsets.MonthBegin(1)
rem = rem.rename(columns={"Valor": "rem_12m"})[["month", "rem_12m"]]

# ---------------------------------------------------------------- 5. Merge
monthly = (
    cpi.reset_index()
    .merge(nat, on="month", how="left")
    .merge(grp, on="month", how="left")
    .merge(rem, on="month", how="left")
)
monthly = monthly[monthly["month"] >= "2018-01-01"]  # trailing 12m needs a year of history

num = monthly.select_dtypes("number").columns
monthly[num] = monthly[num].round(2)
monthly.to_csv(OUT, index=False)

# ---------------------------------------------------------------- 6. Checks
assert monthly["month"].is_unique, "duplicate months"
assert monthly["month"].is_monotonic_increasing, "not sorted"
gaps = pd.date_range(monthly["month"].min(), monthly["month"].max(), freq="MS").difference(monthly["month"])
assert gaps.empty, f"missing months: {list(gaps)}"

print(f"Saved {OUT}: {len(monthly)} rows, {monthly['month'].min():%Y-%m} to {monthly['month'].max():%Y-%m}")
print("\nSpot checks (compare with INDEC / UTDT reports):")
show = ["month", "infl_m", "infl_12m_trailing", "known_m", "known_12m", "hh_mean", "hh_median", "rem_12m"]
print(monthly[monthly["month"].isin(pd.to_datetime(["2023-01-01", "2023-12-01", "2024-01-01", "2025-11-01"]))][show].to_string(index=False))
print("\nNon-missing values per column in the main window (Jan 2023 - Dec 2024):")
win = monthly["month"].between("2023-01-01", "2024-12-01")
print(monthly.loc[win].notna().sum().to_string())
