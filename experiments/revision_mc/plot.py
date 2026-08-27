"""Main Monte Carlo figures for the revised manuscript."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main(root: Path) -> None:
    results = root / "results"
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    summary = pd.read_csv(results / "summary.csv")
    comparisons = pd.read_csv(results / "paired_degree_comparisons.csv")
    regimes = summary.regime.unique()

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharex=False)
    for axis, regime in zip(axes.flat, regimes):
        subset = summary[summary.regime == regime]
        for estimator in ["ols", "lad", "huber", "matched_mle", "weak_cf", "wpmm1_gaussian", "wpmm3_gaussian"]:
            series = subset[subset.estimator == estimator].sort_values("n")
            if not series.empty:
                axis.plot(series.n, series.mae_combined, marker="o", label=estimator)
        axis.set_title(regime.replace("_", " "))
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.grid(alpha=0.25)
    axes.flat[-1].axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.supxlabel("sample size")
    fig.supylabel("combined coefficient MAE")
    fig.tight_layout()
    fig.savefig(figures / "revision_mc_mae.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.5, 4.5))
    labels = comparisons.regime.str.replace("_", " ") + ", n=" + comparisons.n.astype(str)
    center = comparisons.mean_mae_difference
    axis.errorbar(
        range(len(comparisons)),
        center,
        yerr=[center - comparisons.ci_low, comparisons.ci_high - center],
        fmt="o",
        capsize=3,
    )
    axis.axhline(0.0, color="black", lw=0.8)
    axis.set_xticks(range(len(comparisons)), labels, rotation=45, ha="right")
    axis.set_ylabel("paired MAE difference: degree 3 minus degree 1")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "revision_mc_paired_degree.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures to {figures}")


if __name__ == "__main__":
    main(Path(__file__).parent)
