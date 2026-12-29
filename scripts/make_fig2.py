#!/usr/bin/env python3
"""
make_fig2.py — generates fig2_signals.pdf (Fig. 2) for the BDCAT audit paper.

Two-panel calibration figure:
  (A) daily Suez transit capacity from IMF PortWatch, full 61-day window
  (B) the three daily severity series, z-scored onto a common axis

Reads the frozen project results directly — no synthetic/demo path, no
interpolation, no gap filling. Days absent from the filtered corpus are
plotted as gaps.

SERIES (matching scripts/analyze_severity.py exactly)
    ground truth  data/ground_truth/portwatch_suez_transits_daily.csv
                  capacity (pre-specified primary), n_total (secondary)   61 days
    LLM           results/llm_daily_severity_filtered.csv  llm_severity   54 days
    LDA           results/lda_daily_severity_filtered.csv  lda_severity   54 days
    volume        results/relevance_daily_counts.csv       n_relevant     61 days

NOTE ON THE VOLUME BASELINE: the gated news-volume baseline is defined on all
61 days (see paper Sec. III-C); Table II's -0.171 / -0.284 reproduce only on
that support. Restricted to the 54 filtered days it is -0.185 / -0.292. It is
therefore plotted on 61 days so the figure and Table II agree.

Run from the project root:
    ./.venv/bin/python scripts/make_fig2.py
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "fig2_signals.pdf"
OUT_PNG = ROOT / "fig2_signals.png"   # preview only; submit the PDF

GT_CSV = ROOT / "data/ground_truth/portwatch_suez_transits_daily.csv"
LLM_CSV = ROOT / "results/llm_daily_severity_filtered.csv"
LDA_CSV = ROOT / "results/lda_daily_severity_filtered.csv"
VOL_CSV = ROOT / "results/relevance_daily_counts.csv"

BLOCKAGE = ("2021-03-23", "2021-03-29")
WINDOW = ("2021-03-01", "2021-04-30")

# IEEEtran conference \columnwidth = 3.45in. Height capped at 2.55in: the
# paper is at its page limit, so no bbox="tight" — the PDF media box is
# exactly this size.
FIGSIZE = (3.45, 2.55)

C_GT = "#1F6F6B"
C_LLM = "#D95F02"
C_LDA = "#3B4CC0"
C_VOL = "#8A8A8A"
C_BAND = "#C0392B"

# Table II, filtered corpus (paper Sec. IV-B). Pearson to 3dp.
TARGETS = {
    ("LLM", "capacity"): -0.419, ("LLM", "n_total"): -0.494,
    ("LDA", "capacity"): -0.306, ("LDA", "n_total"): -0.333,
    ("Volume", "capacity"): -0.171, ("Volume", "n_total"): -0.284,
}


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "lines.linewidth": 1.0,
        "pdf.fonttype": 42,   # embed TrueType, not Type 3 — IEEE PDF eXpress
        "ps.fonttype": 42,
    })


def load(path, col):
    """date -> float, straight from the frozen CSVs."""
    with open(path) as fh:
        return {r["date"]: float(r[col]) for r in csv.DictReader(fh)}


def to_series(d):
    """Reindex onto the full 61-day window so absent days become NaN gaps."""
    idx = pd.date_range(*WINDOW, freq="D")
    s = pd.Series({pd.Timestamp(k): v for k, v in d.items()}, dtype="float64")
    return s.reindex(idx)


def zscore(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and np.isfinite(sd) and sd > 0 else s - s.mean()


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    """Rank correlation as computed in analyze_severity.py (argsort ranks)."""
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def verify(plotted, gts):
    """Recompute r and rho for every plotted Panel B series against both GT
    variables, on exactly the days plotted. Returns (ok, lines)."""
    ok, lines = True, []
    lines.append(f"{'series':8s} {'GT':9s} {'n':>3s}  {'Pearson':>8s} {'target':>7s}  "
                 f"{'delta':>6s}  {'Spearman':>8s}")
    for name, s in plotted.items():
        for gname, g in gts.items():
            days = s.dropna().index.intersection(g.dropna().index)
            a = s.loc[days].to_numpy()
            b = g.loc[days].to_numpy()
            r, rho = pearson(a, b), spearman(a, b)
            tgt = TARGETS[(name, gname)]
            delta = r - tgt
            hit = abs(round(r, 3) - tgt) < 1e-9
            ok &= hit
            lines.append(f"{name:8s} {gname:9s} {len(days):3d}  {r:+8.3f} {tgt:+7.3f}  "
                         f"{delta:+6.3f}  {rho:+8.3f}  {'OK' if hit else 'MISMATCH'}")
    return ok, lines


def build(cap, llm, lda, vol):
    style()
    fig, (ax_a, ax_b) = plt.subplots(
        2, 1, figsize=FIGSIZE, sharex=True,
        gridspec_kw={"height_ratios": [1, 1.25], "hspace": 0.18},
    )

    b0, b1 = pd.Timestamp(BLOCKAGE[0]), pd.Timestamp(BLOCKAGE[1])

    # ---- Panel A: physical ground truth (61 days, capacity) ----
    ax_a.plot(cap.index, cap.to_numpy() / 1e6, color=C_GT, solid_capstyle="round", zorder=3)
    ax_a.set_ylabel("transit vol. (M)", labelpad=2)
    ax_a.text(-0.145, 1.02, "A", transform=ax_a.transAxes,
              fontweight="bold", fontsize=7.5, va="bottom", ha="left")
    ax_a.text(-0.075, 1.02, "Physical ground truth (PortWatch)", transform=ax_a.transAxes,
              fontsize=6.5, va="bottom", ha="left")

    # ---- Panel B: extracted signals, standardised ----
    # Linestyle carries the distinction, not hue alone — reviewers print in grayscale.
    for s, label, color, ls, lw, z in [
        (llm, "LLM severity", C_LLM, "-", 1.05, 4),
        (lda, "LDA severity", C_LDA, (0, (3.2, 1.3)), 0.95, 3),
        (vol, "news volume", C_VOL, (0, (1.0, 1.2)), 0.9, 2),
    ]:
        ax_b.plot(s.index, zscore(s).to_numpy(), label=label,
                  color=color, linestyle=ls, linewidth=lw, zorder=z)

    ax_b.set_ylabel("severity (z)", labelpad=2)
    ax_b.text(-0.145, 1.02, "B", transform=ax_b.transAxes,
              fontweight="bold", fontsize=7.5, va="bottom", ha="left")
    ax_b.text(-0.075, 1.02, "Extracted severity signals (filtered corpus)",
              transform=ax_b.transAxes, fontsize=6.5, va="bottom", ha="left")
    ax_b.axhline(0, color="black", alpha=0.18, linewidth=0.5, zorder=1)

    # Legend below the axes: inside Panel B it collides with the LDA trace
    # in the pre-event weeks, where the series are at their most volatile.
    handles, labels = ax_b.get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center", frameon=False, ncol=3,
                     bbox_to_anchor=(0.58, 0.004), handlelength=2.0,
                     columnspacing=1.1, handletextpad=0.35)
    for t in leg.get_texts():
        t.set_fontsize(6)

    # ---- shared decoration ----
    for ax in (ax_a, ax_b):
        ax.axvspan(b0, b1, color=C_BAND, alpha=0.09, lw=0, zorder=0)
        for edge in (b0, b1):
            ax.axvline(edge, color=C_BAND, alpha=0.35, lw=0.5, ls="--", zorder=1)
        ax.set_xlim(pd.Timestamp(WINDOW[0]), pd.Timestamp(WINDOW[1]))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.margins(y=0.12)

    ax_a.annotate("blockage", xy=(b0 + (b1 - b0) / 2, 0.97),
                  xycoords=("data", "axes fraction"),
                  ha="center", va="top", fontsize=5.8, color=C_BAND)

    ax_b.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax_b.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO))

    fig.subplots_adjust(left=0.145, right=0.995, top=0.925, bottom=0.185)
    return fig


def main():
    cap = to_series(load(GT_CSV, "capacity"))
    ntot = to_series(load(GT_CSV, "n_total"))
    llm = to_series(load(LLM_CSV, "llm_severity"))
    lda = to_series(load(LDA_CSV, "lda_severity"))
    vol = to_series(load(VOL_CSV, "n_relevant"))

    print(f"days present — capacity {cap.notna().sum()}, n_total {ntot.notna().sum()}, "
          f"LLM {llm.notna().sum()}, LDA {lda.notna().sum()}, volume {vol.notna().sum()}")

    ok, lines = verify({"LLM": llm, "LDA": lda, "Volume": vol},
                       {"capacity": cap, "n_total": ntot})
    print("\nVERIFICATION vs Table II (recomputed on exactly the plotted days)")
    print("\n".join(lines))
    if not ok:
        print("\nSTOP: a plotted series does not reproduce Table II. "
              "Figure and table are on different subsets.", file=sys.stderr)
        sys.exit(1)
    print("\nall six Pearson coefficients match Table II to 3 dp")

    fig = build(cap, llm, lda, vol)
    fig.savefig(OUT)   # no bbox='tight': media box stays exactly FIGSIZE
    fig.savefig(OUT_PNG, dpi=600)
    print(f"wrote {OUT.relative_to(ROOT)}  ({FIGSIZE[0]}in x {FIGSIZE[1]}in)")
    print(f"wrote {OUT_PNG.relative_to(ROOT)} (600 dpi preview)")


if __name__ == "__main__":
    main()
