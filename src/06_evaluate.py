"""
06_evaluate.py — Step 7: compare synthetic households with real ones.

Run from the project folder:  python src/06_evaluate.py

Inputs:  outputs/agent_responses/responses.jsonl, data/processed/personas.csv,
         data/processed/monthly.csv
Outputs (outputs/results/):
  agent_monthly.csv   agents aggregated like UTDT, one row per month x condition
  comparison.csv      real vs synthetic vs experts vs reality, one row per month
  metrics.csv         7b: how close each forecaster is to real households
  copying.csv         how often agents copy a number from their prompt
  test1_bias.csv      Test 1: forecast error vs what actually happened
  test2_reaction.csv  Test 2: reaction to the latest monthly print
  test3_gaps.csv      Test 3: regional and income gaps
  leakage.csv         7d: memory checks
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, trim_mean

RES = Path("outputs/results")
RES.mkdir(parents=True, exist_ok=True)

W = {"CABA": 0.07, "GBA": 0.24, "Interior": 0.69}   # approximate population shares (notes.md)
COND = {"dated": "v1", "nonumbers": "v2b", "masked": "masked"}
PERIODS = {"main 2023-24": ("2023-01", "2024-12"), "holdout 2025": ("2025-01", "2025-12")}


def utdt_mean(x):
    """Mean after cutting the lowest and highest 10% of answers, like UTDT."""
    x = x.dropna()
    return trim_mean(x, 0.1) if len(x) else np.nan


def period_of(month):
    for name, (a, b) in PERIODS.items():
        if a <= month <= b:
            return name
    return None


# ------------------------------------------------------------------ load
resp = pd.read_json("outputs/agent_responses/responses.jsonl", lines=True, dtype={"month": str})
personas = pd.read_csv("data/processed/personas.csv")
monthly = pd.read_csv("data/processed/monthly.csv", parse_dates=["month"])
monthly["m"] = monthly["month"].dt.strftime("%Y-%m")

df = resp.merge(personas[["persona_id", "region", "income_group"]], on="persona_id")
df["cond"] = df["condition"].map(COND)
df = df.merge(monthly[["m", "known_m", "known_12m"]], left_on="month", right_on="m")

# ------------------------------------------------------------------ 7a. aggregate like UTDT
rows = []
for (cond, month), g in df.groupby(["cond", "month"]):
    region_means = g.groupby("region")["value"].apply(utdt_mean)
    income_means = g.groupby("income_group")["value"].apply(utdt_mean)
    v = g["value"]
    rows.append({
        "cond": cond, "month": month,
        "agent_mean": sum(region_means[r] * w for r, w in W.items()),  # national, population-weighted
        "agent_median": v.median(),
        "agent_caba": region_means["CABA"], "agent_gba": region_means["GBA"],
        "agent_interior": region_means["Interior"],
        "agent_low": income_means["low"], "agent_high": income_means["high"],
        "said_no_se": g["followup"].mean(),
        "no_number": v.isna().mean(),
        "distinct_values": v.nunique(),
        # copying: answer within 0.5 points of a number shown in the prompt
        "copied_12m": ((v - g["known_12m"]).abs() <= 0.5).mean(),
        "copied_monthly": ((v - g["known_m"]).abs() <= 0.5).mean(),
    })
agent = pd.DataFrame(rows)
agent.round(2).to_csv(RES / "agent_monthly.csv", index=False)

# one wide table: real vs synthetic, one row per month
wide = agent.pivot(index="month", columns="cond", values=["agent_mean", "agent_median"])
wide.columns = [f"{a}_{c}" for a, c in wide.columns]
comp = monthly.set_index("m")[[
    "hh_mean", "hh_median", "hh_caba", "hh_gba", "hh_interior", "hh_low", "hh_high",
    "rem_12m", "known_m", "known_12m", "infl_12m_forward",
]].join(wide, how="inner").reset_index().rename(columns={"m": "month"})
comp["period"] = comp["month"].map(period_of)
comp.round(2).to_csv(RES / "comparison.csv", index=False)

# ------------------------------------------------------------------ 7b. closeness to real households
FORECASTERS = {
    "Agents v1 (numbers)": "agent_mean_v1",
    "Agents v2b (no numbers)": "agent_mean_v2b",
    "Experts (REM)": "rem_12m",
    "Naive (last 12 months)": "known_12m",
}


def closeness(d, col, target="hh_mean"):
    d = d.dropna(subset=[col, target])
    diff = d[col] - d[target]
    move_f, move_t = d[col].diff(), d[target].diff()
    both = move_f.notna() & (move_f != 0) & (move_t != 0)
    return {
        "months": len(d),
        "mean_error": diff.mean(),                       # + = expects more inflation than households
        "mean_abs_error": diff.abs().mean(),
        "rank_corr": spearmanr(d[col], d[target]).statistic,
        "same_direction": (np.sign(move_f[both]) == np.sign(move_t[both])).mean(),
    }


rows = []
for period in PERIODS:
    d = comp[comp["period"] == period]
    for name, col in FORECASTERS.items():
        rows.append({"period": period, "forecaster": name, **closeness(d, col)})
metrics = pd.DataFrame(rows)

# whom do the agents resemble? distance to households vs experts vs the naive rule
rows = []
for period in PERIODS:
    d = comp[comp["period"] == period]
    for cond in ("v1", "v2b"):
        a = d[f"agent_mean_{cond}"]
        rows.append({
            "period": period, "agents": cond,
            "MAE_vs_households": (a - d["hh_mean"]).abs().mean(),
            "MAE_vs_experts": (a - d["rem_12m"]).abs().mean(),
            "MAE_vs_naive_rule": (a - d["known_12m"]).abs().mean(),
        })
resemble = pd.DataFrame(rows)
resemble["closest_to"] = resemble[["MAE_vs_households", "MAE_vs_experts", "MAE_vs_naive_rule"]].idxmin(axis=1).str.replace("MAE_vs_", "")
metrics.round(3).to_csv(RES / "metrics.csv", index=False)
resemble.round(2).to_csv(RES / "resemblance.csv", index=False)

# ------------------------------------------------------------------ copying
copying = agent.assign(period=agent["month"].map(period_of)).groupby(["cond", "period"])[
    ["copied_12m", "copied_monthly", "said_no_se", "no_number", "distinct_values"]].mean()
copying.round(3).to_csv(RES / "copying.csv")

# ------------------------------------------------------------------ Test 1: bias vs reality
rows = []
d1 = comp.dropna(subset=["infl_12m_forward"])
for period in PERIODS:
    d = d1[d1["period"] == period]
    for name, col in {"Households (mean)": "hh_mean", **FORECASTERS}.items():
        e = (d[col] - d["infl_12m_forward"]).dropna()
        rows.append({"period": period, "forecaster": name, "months": len(e),
                     "mean_error_vs_reality": e.mean(), "mean_abs_error_vs_reality": e.abs().mean(),
                     "share_too_high": (e > 0).mean()})
test1 = pd.DataFrame(rows)
test1.round(2).to_csv(RES / "test1_bias.csv", index=False)

# ------------------------------------------------------------------ Test 2: reaction to the latest print
d = comp.sort_values("month").copy()
d["d_print"] = d["known_m"].diff()
rows = []
for name, col in {"Households": "hh_mean", "Agents v1": "agent_mean_v1", "Agents v2b": "agent_mean_v2b"}.items():
    d["d_y"] = d[col].diff()
    fit = smf.ols("d_y ~ d_print", data=d.dropna(subset=["d_y", "d_print"])).fit()
    lo, hi = fit.conf_int().loc["d_print"]
    rows.append({"who": name, "months": int(fit.nobs), "slope": fit.params["d_print"],
                 "ci_low": lo, "ci_high": hi, "r2": fit.rsquared})
test2 = pd.DataFrame(rows)
test2.round(3).to_csv(RES / "test2_reaction.csv", index=False)

# ------------------------------------------------------------------ Test 3: group gaps (main window only)
g = agent.merge(monthly[["m", "hh_gba", "hh_interior", "hh_low", "hh_high"]], left_on="month", right_on="m")
g = g[g["month"].between("2023-01", "2024-12")]
rows = []
for cond in ("v1", "v2b"):
    s = g[g["cond"] == cond]
    for gap, (ra, rb, ha, hb) in {
        "GBA - Interior": ("agent_gba", "agent_interior", "hh_gba", "hh_interior"),
        "Low - High income": ("agent_low", "agent_high", "hh_low", "hh_high"),
    }.items():
        agent_gap, hh_gap = s[ra] - s[rb], s[ha] - s[hb]
        rows.append({"agents": cond, "gap": gap, "months": len(s),
                     "households_avg_gap": hh_gap.mean(), "agents_avg_gap": agent_gap.mean(),
                     "same_sign_share": (np.sign(agent_gap) == np.sign(hh_gap)).mean()})
test3 = pd.DataFrame(rows)
test3.round(2).to_csv(RES / "test3_gaps.csv", index=False)

# ------------------------------------------------------------------ 7d. leakage / memory
masked_months = agent.loc[agent["cond"] == "masked", "month"]
lk = agent[agent["month"].isin(masked_months)].pivot(index="month", columns="cond", values="agent_median")
lk = lk.join(comp.set_index("month")[["hh_median", "known_12m"]])
lk["dated_minus_masked"] = lk["v1"] - lk["masked"]
lk.round(2).to_csv(RES / "leakage.csv")

v2b_mem = resemble[resemble["agents"] == "v2b"][["period", "MAE_vs_households"]].merge(
    metrics[metrics["forecaster"] == "Naive (last 12 months)"][["period", "mean_abs_error"]].rename(
        columns={"mean_abs_error": "naive_MAE_vs_households"}), on="period")
v2b_mem["v2b_relative_to_naive"] = v2b_mem["MAE_vs_households"] / v2b_mem["naive_MAE_vs_households"]

# ------------------------------------------------------------------ print summary
pd.set_option("display.width", 160)
fmt = lambda t: t.round(2).to_string(index=False)
print("\n=== 7b. How close to REAL HOUSEHOLDS (mean expectation, points) ===")
print(fmt(metrics))
print("\n=== Whom do the agents resemble? (MAE, points; smaller = closer) ===")
print(fmt(resemble))
print("\n=== Copying: share of answers equal to a number in the prompt ===")
print(copying.round(2).to_string())
print("\n=== Test 1: error vs what ACTUALLY happened (months with data) ===")
print(fmt(test1))
print("\n=== Test 2: change in expectation per 1-point change in latest monthly print ===")
print(fmt(test2))
print("\n=== Test 3: group gaps, Jan 2023 - Dec 2024 (points) ===")
print(fmt(test3))
print("\n=== 7d. Leakage: does showing the date change the answer? (medians) ===")
print(lk.round(1).to_string())
print("\n=== 7d. v2b before vs after the model's training cutoff ===")
print(fmt(v2b_mem))
print(f"\nSaved results to {RES}/")
