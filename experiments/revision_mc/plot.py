"""Main Monte Carlo figures for the revised manuscript."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Springer asks for 8-12 pt lettering at final size. The sn-jnl text width is
# 372 pt = 5.15 in, so a figure authored 7.2 in wide and set at \textwidth is
# scaled by about 0.71: 12 pt in the source lands at roughly 8.5 pt on the
# page. The same source sizes are used in all four cited experiments so that
# lettering is consistent across the figures, as the guide also requires.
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
    summary = pd.read_csv(results / "summary.csv")
    comparisons = pd.read_csv(results / "paired_degree_comparisons.csv")
    regimes = summary.regime.unique()

    # Colour is bound to the estimator, not to its position in the panel. The
    # matched likelihood is absent from the contaminated and stable cells, so
    # leaving the cycler to allocate colours gave the same estimator different
    # colours in different panels.
    order = ["ols", "lad", "huber", "matched_mle", "weak_cf",
             "wpmm1_gaussian", "wpmm3_gaussian"]
    colors = {name: f"C{i}" for i, name in enumerate(order)}

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharex=False)
    for axis, regime in zip(axes.flat, regimes):
        subset = summary[summary.regime == regime]
        for estimator in order:
            series = subset[subset.estimator == estimator].sort_values("n")
            if not series.empty:
                axis.plot(series.n, series.mae_combined, marker="o",
                          color=colors[estimator], label=estimator)
        axis.set_title(regime.replace("_", " "))
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.grid(alpha=0.25)
    axes.flat[-1].axis("off")
    # The sixth panel is empty (there are five regimes), so the legend goes
    # there rather than inside a data panel. Handles are collected across all
    # panels: matched_mle appears only in the Cauchy and Student cells, and a
    # legend built from the first panel alone would silently omit it.
    found: dict[str, object] = {}
    for axis in axes.flat:
        for handle, label in zip(*axis.get_legend_handles_labels()):
            found.setdefault(label, handle)
    labels = [name for name in order if name in found]
    axes.flat[-1].legend([found[name] for name in labels], labels,
                         loc="center", frameon=False)
    fig.supxlabel("sample size")
    fig.supylabel("combined coefficient MAE")
    fig.tight_layout()
    fig.savefig(figures / "revision_mc_mae.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.5, 3.8))
    # Short regime names, matching the row labels of the manuscript's Table 1.
    # The full names rotated at 45 degrees ran into the ordinate label.
    short = {
        "contaminated_gaussian": "contaminated",
        "pure_cauchy": "Cauchy",
        "student_t_df3": r"$t_3$",
        "student_t_df5": r"$t_5$",
        "sym_alpha_stable": r"$S\alpha S$",
    }
    labels = (comparisons.regime.map(lambda r: short.get(r, r.replace("_", " ")))
              + ", " + comparisons.n.astype(str))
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
    axis.set_ylabel("paired MAE difference,\nWPMM3 minus WPMM1")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "revision_mc_paired_degree.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures to {figures}")


if __name__ == "__main__":
    main(Path(__file__).parent)
