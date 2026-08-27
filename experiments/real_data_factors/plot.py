"""Publication figure for the ordered factor-data application."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Springer asks for 8-12 pt lettering at final size; the sn-jnl text width is
# 372 pt = 5.15 in, so a figure authored 7 in wide and set at 0.94\textwidth is
# scaled by about 0.69 and 12 pt in the source lands at roughly 8.3 pt on the
# page. The same sizes are used in all four cited experiments.
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})


def main(root: Path) -> None:
    results = root / "results"
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    folds = pd.read_csv(results / "cv_folds.csv")
    paired = pd.read_csv(results / "paired_block_comparisons.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))

    # Left panel: paired differences, not levels. The six MAE levels agree to
    # three decimals, so a bar chart of them is a row of identical bars and
    # carries no information; the paired block-bootstrap differences are what
    # separate the estimators and what the text reports.
    paired = paired.sort_values("mean_mae_difference")
    ypos = range(len(paired))
    axes[0].errorbar(
        paired.mean_mae_difference, ypos,
        xerr=[paired.mean_mae_difference - paired.ci_low,
              paired.ci_high - paired.mean_mae_difference],
        fmt="o", color="#4878a8", ecolor="#4878a8", capsize=3, lw=1.4,
    )
    axes[0].axvline(0.0, color="0.35", lw=1.0, ls="--")
    axes[0].set_yticks(list(ypos))
    axes[0].set_yticklabels(paired.baseline)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("paired MAE difference, WPMM3 minus baseline")
    axes[0].grid(axis="x", alpha=0.25)
    # Springer artwork rule: figure parts are denoted by lowercase letters and
    # named in the caption, not by a title inside the illustration.
    axes[0].set_title("(a)", loc="left")

    for estimator in ["ols", "huber", "wpmm1_gaussian", "wpmm3_gaussian"]:
        subset = folds[folds.estimator == estimator].sort_values("test_year")
        axes[1].plot(subset.test_year, subset.mae, marker="o", label=estimator)
    axes[1].set_xlabel("test year")
    axes[1].set_ylabel("MAE")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    axes[1].set_title("(b)", loc="left")
    fig.tight_layout()
    output = figures / "factor_regression_oos.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {output}")


if __name__ == "__main__":
    main(Path(__file__).parent)
