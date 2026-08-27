"""Figure for the 49-portfolio screen.

Panel a: the paired out-of-sample difference for every industry, sorted, with
the portfolio the manuscript reports marked, and the dependence-aware interval
for the universe drawn across the axis. Panel b: the frozen screen descriptor
against that difference, which is what a refuted pre-registered hypothesis looks
like.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

# Springer asks for 8-12 pt lettering at final size; the sn-jnl text width is
# 372 pt = 5.15 in, so a figure authored 7 in wide and set at 0.94\textwidth is
# scaled by about 0.69 and 12 pt in the source lands at roughly 8.3 pt on the
# page. The same sizes are used in all the cited experiments.
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})

RESULTS = Path(__file__).parent / "results"
FIGS = Path(__file__).parent / "figures"
FIGS.mkdir(exist_ok=True)


def main() -> None:
    config = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())
    summary = pd.read_csv(RESULTS / "summary.csv")
    findings = json.loads((RESULTS / "findings.json").read_text())
    published = config["published_industry"]

    ordered = summary.sort_values("A_difference").reset_index(drop=True)
    marked = int(ordered.index[ordered.industry == published][0])
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)

    ax = axes[0]
    colors = ["0.35"] * len(ordered)
    colors[marked] = "C3"
    ax.bar(np.arange(len(ordered)), ordered.A_difference, color=colors, width=0.85)
    ax.axhspan(findings["pooled_ci_low"], findings["pooled_ci_high"], color="C0", alpha=0.35,
               zorder=0, label="universe 95 % interval")
    ax.axhline(findings["pooled_mean_paired_difference"], color="C0", linewidth=1.4, zorder=1)
    ax.axhline(0.0, color="black", linewidth=0.8, zorder=2)
    ax.annotate(
        published,
        xy=(marked, ordered.A_difference.iloc[marked]),
        xytext=(marked - 15, ordered.A_difference.max() * 0.72),
        color="C3",
        arrowprops={"arrowstyle": "-", "color": "C3", "linewidth": 0.8},
    )
    ax.set_xlim(-1.5, len(ordered) + 0.5)
    ax.set_xlabel("industry portfolio, sorted")
    ax.set_ylabel("paired OOS MAE difference,\nWPMM3 minus WPMM1")
    ax.set_title("(a)", loc="left")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1]
    passed = summary.screen_pass.to_numpy(bool)
    ax.scatter(summary.core[passed], summary.A_difference[passed], s=18, color="0.35",
               label="core gate: pass")
    ax.scatter(summary.core[~passed], summary.A_difference[~passed], s=30, color="C1",
               marker="s", label="core gate: fail")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.axvline(config["screen"]["max_core"], color="C1", linestyle="--", linewidth=1.0)
    ax.axvline(config["screen"]["gaussian_core_reference"], color="0.6", linestyle=":",
               linewidth=1.0)
    ax.set_xticks([1.9, 2.0, 2.1, 2.2, 2.3])
    ax.set_xlabel(r"residual core $(Q_{90}-Q_{10})/\mathrm{IQR}$")
    ax.set_title("(b)", loc="left")
    ax.legend(frameon=False, loc="lower left", handletextpad=0.3, borderpad=0.2)

    figure.tight_layout()
    path = FIGS / "industry_screen.png"
    figure.savefig(path, dpi=300)
    plt.close(figure)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
