"""Figure for the Belgium telephone-calls real-data illustration.

Left panel: the scatter with the OLS line dragged up by the 1964-1969 outlier
block versus the predeclared weak-PMM-1 and MM-estimator fits through the
clean trend, with flagged years highlighted. Right panel: weak-PMM-1 residuals,
showing the contaminated block isolated at large positive residuals.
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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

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

RESULTS = Path(__file__).parent / "results"
FIGS = Path(__file__).parent / "figures"
FIGS.mkdir(exist_ok=True)


def main() -> None:
    est = pd.read_csv(RESULTS / "estimates.csv")
    resid = pd.read_csv(RESULTS / "residuals.csv")
    cfg = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())

    def beta(name):
        r = est[est.estimator == name].iloc[0]
        return float(r.b0_hat), float(r.b1_hat)

    year = resid.year.to_numpy(float)
    calls = resid.calls.to_numpy(float)
    xc = year - year.mean()
    known = resid.known_outlier.to_numpy(bool)

    b_ols = beta("ols")
    b_mm = beta("mm_estimator")
    wref = est[
        (est.estimator == cfg["primary_degree1"])
        & np.isclose(est.scale_mult, float(cfg["primary_scale_mult"]))
    ].iloc[0]
    b_w = (float(wref.b0_hat), float(wref.b1_hat))

    grid = np.linspace(xc.min(), xc.max(), 100)
    line = lambda b: b[0] + b[1] * grid

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.0, 3.4))

    axL.scatter(year[~known], calls[~known], c="tab:blue", s=36,
                label="clean years", zorder=3)
    axL.scatter(year[known], calls[known], c="tab:red", marker="^", s=64,
                label="1964-1969 (recording error)", zorder=4)
    axL.plot(grid + year.mean(), line(b_ols), "r--", lw=2,
             label=f"OLS (slope {b_ols[1]:.2f})")
    axL.plot(grid + year.mean(), line(b_w), "g-", lw=2,
             label=f"weak-PMM-1 (slope {b_w[1]:.2f})")
    axL.plot(grid + year.mean(), line(b_mm), color="black", ls=":", lw=2,
             label=f"MM-estimator (slope {b_mm[1]:.2f})")
    axL.set_xlabel("year (19xx)")
    axL.set_ylabel("phone calls (millions)")
    # Springer artwork rule: no titles or captions inside the illustration;
    # figure parts are denoted by lowercase letters and named in the caption.
    axL.set_title("(a)", loc="left")
    axL.legend(fontsize=9, loc="upper left")

    rr = resid.resid_wpmm1.to_numpy(float)
    colors = np.where(known, "tab:red", "tab:blue")
    axR.bar(year, rr, color=colors, width=0.7)
    axR.axhline(0, color="black", lw=0.8)
    axR.set_xlabel("year (19xx)")
    axR.set_ylabel("weak-PMM-1 residual (millions)")
    axR.set_title("(b)", loc="left")

    fig.tight_layout()
    out = FIGS / "phones_real_data.png"
    fig.savefig(out, dpi=150)
    fig.savefig(FIGS / "phones_real_data.pdf")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
