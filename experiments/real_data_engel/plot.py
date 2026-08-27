"""Plot script for Engel real-data experiment.

Produces a multi-panel figure:
1. Fit comparison (OLS, weak-PMM-1 Gaussian, MM, weak-CF)
2. Residual QQ plot (OLS vs weak-PMM-1)
3. CV MAE bar chart (all estimators)
4. Bandwidth plateau (weak-PMM-1 Gaussian sweep)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.ticker import NullFormatter
from scipy import stats

RESULTS = Path(__file__).parent / "results"
FIGS = Path(__file__).parent / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Style. Springer asks for 8-12 pt lettering at final size; the sn-jnl text
# width is 372 pt = 5.15 in, so a figure authored 7 in wide and set at
# 0.95\textwidth is scaled by about 0.70 and 12 pt in the source lands at
# roughly 8.4 pt on the page. The same sizes are used in all four cited
# experiments so the lettering is consistent across figures.
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "figure.dpi": 150,
})


def main() -> None:
    cfg = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())

    estimates = pd.read_csv(RESULTS / "estimates.csv")
    cv_results = pd.read_parquet(RESULTS / "cv_results.parquet")
    inference = pd.read_csv(RESULTS / "inference.csv")
    residuals = pd.read_csv(RESULTS / "residuals.csv")

    data = pd.read_csv(Path(__file__).parent / cfg["data_file"])
    income = data[cfg["predictor"]].to_numpy(float)
    y = data[cfg["response"]].to_numpy(float)
    x = (income - np.median(income)) / cfg.get("income_scale", 1000.0)

    # Four panels do not fit the 5.15 in text width at 12 pt lettering: at that
    # width the legends cover the data and the tick labels collide. The figure
    # is authored at 9.5 in instead, so its lettering lands near 6 pt on the
    # page rather than the 8 pt floor. Splitting or thinning the panels is a
    # content decision, not a formatting one, and is left to the author.
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.0), constrained_layout=True)

    # ===== Panel 1: Fit comparison =====
    ax = axes[0, 0]

    # Sort by income for smooth lines
    sort_idx = np.argsort(income)
    x_sorted = x[sort_idx]
    income_sorted = income[sort_idx]
    y_sorted = y[sort_idx]

    # Plot data points
    ax.scatter(income_sorted, y_sorted, s=12, alpha=0.5, color="gray", label="Data")

    # OLS fit
    ols_row = estimates[estimates.estimator == "ols"].iloc[0]
    b_ols = np.array([ols_row.b0_hat, ols_row.b1_hat])
    y_ols = b_ols[0] + b_ols[1] * x_sorted
    ax.plot(income_sorted, y_ols, "r--", lw=1.5, label="OLS")

    # weak-PMM-1 Gaussian (reference)
    wpmm1_row = estimates[(estimates.estimator == "wpmm1_gaussian") &
                          (estimates.scale_mult == 1.0)]
    if len(wpmm1_row) > 0:
        b_w1 = np.array([wpmm1_row.iloc[0].b0_hat, wpmm1_row.iloc[0].b1_hat])
        y_w1 = b_w1[0] + b_w1[1] * x_sorted
        ax.plot(income_sorted, y_w1, "g-", lw=2, label="weak-PMM-1 (Gaussian, σ=1)")

    # MM estimator
    mm_row = estimates[estimates.estimator == "mm_estimator"].iloc[0]
    b_mm = np.array([mm_row.b0_hat, mm_row.b1_hat])
    y_mm = b_mm[0] + b_mm[1] * x_sorted
    ax.plot(income_sorted, y_mm, "b:", lw=2, label="MM-estimator")

    # weak-CF
    cf_row = estimates[estimates.estimator == "weak_cf"].iloc[0]
    b_cf = np.array([cf_row.b0_hat, cf_row.b1_hat])
    y_cf = b_cf[0] + b_cf[1] * x_sorted
    ax.plot(income_sorted, y_cf, "m-.", lw=1.5, label="weak-CF")

    ax.set_xlabel("Income (Belgian francs)")
    ax.set_ylabel("Food expenditure (Belgian francs/year)")
    # Springer artwork rule: no titles or captions inside the illustration;
    # figure parts are denoted by lowercase letters and named in the caption.
    ax.set_title("(a)", loc="left")
    ax.legend(loc="upper left", framealpha=0.9)

    # ===== Panel 2: Residual QQ plot =====
    ax = axes[0, 1]

    r_ols = residuals.resid_ols.values
    r_wpmm = residuals.resid_wpmm1.values

    # QQ plot against standard normal
    for r, label, color, marker in [
        (r_ols, "OLS residuals", "red", "o"),
        (r_wpmm, "weak-PMM-1 residuals", "green", "s"),
    ]:
        osm, osr = stats.probplot(r, dist="norm", fit=False)
        ax.plot(osm, osr, marker=marker, linestyle="", ms=4, alpha=0.7,
                color=color, label=label)

    # Identity line
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    lim = max(max(abs(xlim[0]), abs(xlim[1])), max(abs(ylim[0]), abs(ylim[1])))
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8, alpha=0.5)

    ax.set_xlabel("Theoretical quantiles (Normal)")
    ax.set_ylabel("Sample quantiles")
    ax.set_title("(b)", loc="left")
    ax.legend(loc="lower right")

    # ===== Panel 3: CV MAE bar chart =====
    ax = axes[1, 0]

    cv = cv_results.sort_values("cv_mean_mae")
    # Color code: baselines vs weak
    colors = []
    for est in cv.estimator:
        if est in ["ols", "lad", "huber", "tukey_biweight", "s_estimator", "mm_estimator", "cauchy_mle_plugin"]:
            colors.append("steelblue")
        elif est in ["weak_cf", "wpmm1_gaussian", "wpmm3_gaussian"]:
            colors.append("forestgreen")
        else:
            colors.append("gray")

    bars = ax.barh(range(len(cv)), cv.cv_mean_mae, color=colors, alpha=0.7,
                   edgecolor="black", linewidth=0.5)
    ax.set_yticks(range(len(cv)))
    ax.set_yticklabels(cv.estimator)
    ax.set_xlabel("CV MAE (food expenditure)")
    ax.set_title("(c)", loc="left")
    ax.invert_yaxis()

    # Add value labels
    for i, (est, mae) in enumerate(zip(cv.estimator, cv.cv_mean_mae)):
        if not np.isnan(mae):
            ax.text(mae + 0.5, i, f"{mae:.1f}", va="center", fontsize=8)

    # ===== Panel 4: Bandwidth plateau (weak-PMM-1 Gaussian sweep) =====
    ax = axes[1, 1]

    # Extract weak-PMM-1 Gaussian sweep
    sweep = estimates[(estimates.estimator.str.startswith("wpmm1_gaussian"))].copy()
    sweep = sweep.sort_values("scale_mult")

    # Convert to original income scale for slope interpretation
    # Actually slope_per_1000_income is already correctly scaled
    ax.plot(sweep.scale_mult, sweep.slope_per_1000_income, "go-", lw=2, ms=6,
            label="weak-PMM-1 Gaussian")

    # Reference lines: OLS, LAD, MM
    ols_slope = estimates[estimates.estimator == "ols"].iloc[0].slope_per_1000_income
    lad_slope = estimates[estimates.estimator == "lad"].iloc[0].slope_per_1000_income
    mm_slope = estimates[estimates.estimator == "mm_estimator"].iloc[0].slope_per_1000_income

    ax.axhline(ols_slope, color="red", ls="--", lw=1, alpha=0.7, label="OLS")
    ax.axhline(lad_slope, color="blue", ls="--", lw=1, alpha=0.7, label="LAD")
    ax.axhline(mm_slope, color="purple", ls="--", lw=1, alpha=0.7, label="MM")

    ax.set_xlabel("Scale multiplier (× MAD/0.6745)")
    ax.set_ylabel("Slope (expenditure per 1000 income)")
    ax.set_title("(d)", loc="left")
    ax.legend(loc="best", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0, 5.0])
    ax.set_xticklabels(["0.5", "1.0", "1.5", "2.0", "3.0", "5.0"])
    # The log locator also labels its own minor ticks (6x10^-1, 4x10^0), which
    # overprint the swept scale multipliers above.
    ax.xaxis.set_minor_formatter(NullFormatter())

    # Save
    out_path = FIGS / "engel_multi_panel.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
