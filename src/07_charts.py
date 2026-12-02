"""
07_charts.py — Step 8: the three charts that tell the story.

Run from the project folder (after 06_evaluate.py):  python src/07_charts.py
Saves PNGs to outputs/charts/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("outputs/charts")
OUT.mkdir(parents=True, exist_ok=True)
RES = Path("outputs/results")

# Same color for the same series on every chart (categorical slots 1-4, validated)
C = {
    "households": "#257de0",   # blue
    "experts": "#f47230",      # orange
    "v1": "#00b894",           # aqua
    "v2b": "#f2a600",          # yellow
    "naive": "#9c9c9c",        # neutral gray
    "reality": "#1a1a1a",      # near-black
}
INK, MUTED = "#1a1a1a", "#6b6b6b"
SOURCE = "Source: UTDT CIF (households), BCRA REM (experts), INDEC; author's simulations with qwen2.5:3b, 120 personas."

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cfcfcf", "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
})


def finish(fig, ax, title, subtitle, path, source_y=-0.06):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=24)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=MUTED)
    fig.text(0.01, source_y, SOURCE, fontsize=7.5, color=MUTED)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


comp = pd.read_csv(RES / "comparison.csv")
comp["date"] = pd.to_datetime(comp["month"])

# ------------------------------------------------------------------ Chart 1: the headline
fig, ax = plt.subplots(figsize=(10, 5.6))
lines = [
    ("known_12m", "Last 12 months' inflation (naive rule)", C["naive"], 5, ":", 1.6),
    ("infl_12m_forward", "What actually happened next", C["reality"], 1, "--", 1.6),
    ("rem_12m", "Experts", C["experts"], 3, "-", 2),
    ("hh_median", "Real households", C["households"], 4, "-", 2.6),
    ("agent_median_v1", "AI households, shown numbers (v1)", C["v1"], 6, "-", 2),
    ("agent_median_v2b", "AI households, no numbers (v2b)", C["v2b"], 6, "-", 2),
]
for col, label, color, z, ls, lw in lines:
    ax.plot(comp["date"], comp[col], color=color, ls=ls, lw=lw, label=label, zorder=z)

# direct labels at the right end (identity never by color alone)
last = comp.iloc[-1]
ends = {
    "Real households": last["hh_median"], "AI, shown numbers": last["agent_median_v1"],
    "AI, no numbers": last["agent_median_v2b"], "Experts": last["rem_12m"],
}
label_y = {"AI, shown numbers": 46, "Real households": 31, "Experts": 16, "AI, no numbers": 3}  # spread so they don't collide
for name, y in label_y.items():
    ax.text(last["date"] + pd.Timedelta(days=12), y, name, fontsize=8.5, color=INK, va="center")
ax.annotate("Nov 2024: most AI agents copied the\nmonthly figure (3.5%) instead",
            xy=(pd.Timestamp("2024-11-01"), 8), xytext=(pd.Timestamp("2024-01-10"), 325),
            fontsize=8, color=MUTED, arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=0.8))

ax.axvspan(pd.Timestamp("2024-12-20"), comp["date"].max() + pd.Timedelta(days=10), color="#f4f4f4", zorder=0)
ax.text(pd.Timestamp("2025-01-10"), 290, "2025: after the model's\ntraining data", fontsize=8, color=MUTED, va="top")
ax.set_ylim(0, 340)
ax.set_xlim(comp["date"].min(), comp["date"].max() + pd.Timedelta(days=110))
ax.set_ylabel("Expected inflation, next 12 months (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False, fontsize=8.5)
finish(fig, ax,
       "Shown an official number, AI households repeat it; real Argentines don't",
       "Median 12-month inflation expectation, Jan 2023 – Dec 2025",
       OUT / "01_headline.png", source_y=-0.1)

# ------------------------------------------------------------------ Chart 2: group gaps
gaps = pd.read_csv(RES / "test3_gaps.csv")
groups = ["GBA - Interior", "Low - High income"]
labels = {"GBA - Interior": "Gran Buenos Aires\nminus interior", "Low - High income": "Low-income minus\nhigh-income households"}
series = [
    ("Real households", [gaps.query("agents=='v1' and gap==@g")["households_avg_gap"].item() for g in groups], C["households"]),
    ("AI, shown numbers (v1)", [gaps.query("agents=='v1' and gap==@g")["agents_avg_gap"].item() for g in groups], C["v1"]),
    ("AI, no numbers (v2b)", [gaps.query("agents=='v2b' and gap==@g")["agents_avg_gap"].item() for g in groups], C["v2b"]),
]
fig, ax = plt.subplots(figsize=(8, 5))
w = 0.26
for i, (name, vals, color) in enumerate(series):
    xs = [k + (i - 1) * (w + 0.02) for k in range(len(groups))]
    bars = ax.bar(xs, vals, width=w, color=color, label=name, zorder=3)
    for x, v in zip(xs, vals):
        v = round(v, 1) + 0.0  # avoid "-0.0"
        ax.text(x, v + (0.5 if v >= 0 else -0.5), f"{v:+.1f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK)
ax.axhline(0, color="#9c9c9c", lw=1, zorder=2)
allv = [v for _, vals, _ in series for v in vals]
ax.set_ylim(min(allv) - 2, max(allv) + 2)
ax.set_xticks(range(len(groups)), [labels[g] for g in groups])
ax.grid(axis="x", visible=False)
ax.set_ylabel("Average gap in expected inflation (points)")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
finish(fig, ax,
       "AI households get the differences between groups backwards",
       "Average gap in 12-month expectations between groups, Jan 2023 – Dec 2024",
       OUT / "02_group_gaps.png")

# ------------------------------------------------------------------ Chart 3: accuracy vs reality
t1 = pd.read_csv(RES / "test1_bias.csv")
names = {
    "Households (mean)": ("Real households", C["households"]),
    "Experts (REM)": ("Experts", C["experts"]),
    "Agents v1 (numbers)": ("AI, shown numbers", C["v1"]),
    "Agents v2b (no numbers)": ("AI, no numbers", C["v2b"]),
    "Naive (last 12 months)": ("Naive rule", C["naive"]),
}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=False)
for ax, period, note in zip(axes, ["main 2023-24", "holdout 2025"],
                            ["2023–24: high, volatile inflation", "2025: after the model's training data"]):
    d = t1[t1["period"] == period].copy()
    d["name"] = d["forecaster"].map(lambda f: names[f][0])
    d["color"] = d["forecaster"].map(lambda f: names[f][1])
    d = d.sort_values("mean_abs_error_vs_reality")
    ax.barh(d["name"], d["mean_abs_error_vs_reality"], color=d["color"], height=0.6, zorder=3)
    for y, v in enumerate(d["mean_abs_error_vs_reality"]):
        ax.text(v + d["mean_abs_error_vs_reality"].max() * 0.02, y, f"{v:.0f}", va="center", fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Typical miss vs actual inflation (points)")
    ax.set_title(note, loc="left", fontsize=10, color=INK)
fig.suptitle("Real households predicted 2025 inflation better than economists, and far better than AI",
             x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=1.04)
fig.text(0.01, 0.97, "Mean absolute error of 12-month forecasts vs realized inflation; months with a full year of data",
         fontsize=9.5, color=MUTED)
fig.text(0.01, -0.03, SOURCE, fontsize=7.5, color=MUTED)
fig.tight_layout()
fig.savefig(OUT / "03_accuracy.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT / '03_accuracy.png'}")
