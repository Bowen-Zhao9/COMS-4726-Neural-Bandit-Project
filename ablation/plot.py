"""Ablation figures for issue #8: all eight on/off combinations of shared / bce / adamw, for NB2 and NB3.

    python ablation/plot.py                 # the three figures below in ablation/, and a summary table
    python ablation/plot.py --seeds 5       # only seeds 0-4

ablation_final.png      final cumulative regret (t = T) of every configuration: mean over seeds with a 95% t-interval.
ablation_reduction.png  regret reduction vs. the baseline at t = T, 1 - regret / baseline regret (higher is better):
                        mean over seeds with a 95% bootstrap interval.
ablation_curves.png     mean regret curves of the baseline, each single improvement and all three together.

Rows 1, 2, 3 and 8 come from improvement/shared_committee, improvement/logit_bce, improvement/adamw and reproduce
(ablation_bandit.py reproduces them exactly for the same seed); rows 4-7 from ablation/results.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ablation.run import CONFIGS, DRIFT, EVERY, OPT  # noqa: E402

# Where each configuration's curves live: (folder, file prefix after the algorithm)
SOURCES = {
    "baseline": (REPO / "reproduce" / "results", ""),
    "shared": (REPO / "improvement" / "shared_committee" / "results", "_shared"),
    "bce": (REPO / "improvement" / "logit_bce" / "results", "_bce"),
    "adamw": (REPO / "improvement" / "adamw" / "results", "_adamw"),
    **{c: (HERE / "results", f"_{c}") for c in ("shared_bce", "shared_adamw", "bce_adamw", "shared_bce_adamw")},
}
NAMES = {"shared": "Shared", "bce": "BCE", "adamw": "AdamW"}
ORDER = ["baseline", "shared", "bce", "adamw", "shared_bce", "shared_adamw", "bce_adamw", "shared_bce_adamw"]
T_975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262,
         11: 2.228, 12: 2.201, 13: 2.179, 14: 2.160, 15: 2.145, 16: 2.131, 17: 2.120, 18: 2.110, 19: 2.101, 20: 2.093}

# Chart ink and three colorblind-safe series colors
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
ALGO_COLOR = {"nb2": BLUE, "nb3": ORANGE}
CURVE_STYLE = {  # baseline and full model frame the three single improvements
    "baseline": dict(color=MUTED, ls="--", lw=1.6),
    "shared": dict(color=BLUE, lw=1.6),
    "bce": dict(color=ORANGE, lw=1.6),
    "adamw": dict(color=AQUA, lw=1.6),
    "shared_bce_adamw": dict(color=INK, lw=2.4),
}
STREAMS = {"stat": "Stationary", "nonstat": "Non-stationary"}


def label(config):
    """'baseline' -> 'Baseline', 'shared_bce' -> 'Shared + BCE'."""
    on = [NAMES[n] for n, flag in zip(("shared", "bce", "adamw"), CONFIGS[config]) if flag]
    return " + ".join(on) if on else "Baseline"


def load(config, algo, stream, seeds, T):
    """Curves of the requested seeds, shape (seeds, T // EVERY + 1); every file must exist and be complete."""
    folder, suffix = SOURCES[config]
    curves = []
    for seed in seeds:
        path = folder / f"{algo}{suffix}_{stream}_seed{seed}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing result: {path}")
        curve = np.load(path, allow_pickle=False)
        if curve.shape != (T // EVERY + 1,) or not np.isfinite(curve).all():
            raise ValueError(f"Expected a finite curve of length {T // EVERY + 1}: {path}")
        curves.append(curve)
    return np.stack(curves)


def style_axes(ax, grid):
    ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, length=3, color=AXIS)


thousands = FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1e3:.0f}k")
millions = FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1e6:g}M")
percent = FuncFormatter(lambda v, _: f"{v:.0f}%")


def plot_final(curves, n, T, out):
    """Horizontal bars: one row per configuration, NB2 and NB3 side by side, one panel per stream."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    rows = np.arange(len(ORDER))[::-1]  # baseline at the top
    h = 0.36
    for ax, stream in zip(axes, STREAMS):
        for j, algo in enumerate(("nb2", "nb3")):
            final = np.array([curves[c, algo, stream][:, -1] for c in ORDER])  # (configs, seeds)
            mean = final.mean(1)
            ci = T_975[n] * final.std(1, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(len(ORDER))
            y = rows + (h / 2 + 0.02 if j == 0 else -h / 2 - 0.02)
            ax.barh(y, mean, height=h, color=ALGO_COLOR[algo], label=algo.upper(), zorder=2)
            ax.errorbar(mean, y, xerr=ci, fmt="none", ecolor=INK, elinewidth=1, capsize=2.5, zorder=3)
            ax.axvline(mean[0], color=ALGO_COLOR[algo], lw=0.8, ls=":", zorder=1)  # this algorithm's baseline
        for boundary in (0.5, 3.5, 6.5):  # separate 0 / 1 / 2 / 3 improvements
            ax.axhline(rows[0] - boundary, color=AXIS, lw=0.6)
        ax.set_title(STREAMS[stream], color=INK, fontsize=11)
        ax.set_xlabel(f"Cumulated regret at t = {T:,}", color=INK2, fontsize=9)
        ax.xaxis.set_major_formatter(thousands)
        style_axes(ax, "x")
        ax.set_xlim(0, None)
    axes[0].set_yticks(rows, [label(c) for c in ORDER])
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ALGO_COLOR[a]) for a in ("nb2", "nb3")]
    fig.legend(handles, ["NB2", "NB3"], loc="upper center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.99, 0.01, f"Mean of {n} seeds, bars show 95% CI; dotted line = that algorithm's baseline. Lower is better.",
             ha="right", va="bottom", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


def reduction(curves, config, algo, stream, rng, draws=10_000):
    """Final regret reduction vs. the baseline, 1 - mean(config) / mean(baseline), and its 95% bootstrap interval.
    The seeds of the configuration and of the baseline are resampled independently."""
    c, b = curves[config, algo, stream][:, -1], curves["baseline", algo, stream][:, -1]
    point = 1 - c.mean() / b.mean()
    if len(c) < 2:
        return point, point, point
    ratio = rng.choice(c, (draws, len(c))).mean(1) / rng.choice(b, (draws, len(b))).mean(1)
    lo, hi = np.percentile(1 - ratio, [2.5, 97.5])
    return point, lo, hi


def plot_reduction(curves, n, T, out):
    """Horizontal bars of the regret reduction vs. the baseline at t = T: one row per configuration, NB2 and NB3
    side by side, one panel per stream, one shared x axis. The baseline is the zero line."""
    configs = ORDER[1:]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
    rows = np.arange(len(configs))[::-1]  # single improvements at the top, all three at the bottom
    h = 0.36
    for ax, stream in zip(axes, STREAMS):
        for j, algo in enumerate(("nb2", "nb3")):
            r = 100 * np.array([reduction(curves, c, algo, stream, rng) for c in configs])  # (configs, 3)
            y = rows + (h / 2 + 0.02 if j == 0 else -h / 2 - 0.02)
            ax.barh(y, r[:, 0], height=h, color=ALGO_COLOR[algo], zorder=2)
            ax.errorbar(r[:, 0], y, xerr=[r[:, 0] - r[:, 1], r[:, 2] - r[:, 0]], fmt="none", ecolor=INK,
                        elinewidth=1, capsize=2.5, zorder=3)
            ax.text(r[-1, 2] + 0.8, y[-1], f"{r[-1, 0]:.1f}%", va="center", ha="left", fontsize=8.5, color=INK)
        ax.axvline(0, color=INK2, lw=1, zorder=2.5)  # the baseline
        for boundary in (2.5, 5.5):  # separate 1 / 2 / 3 improvements
            ax.axhline(rows[0] - boundary, color=AXIS, lw=0.6)
        ax.set_title(STREAMS[stream], color=INK, fontsize=11)
        ax.set_xlabel(f"Regret reduction vs. baseline at t = {T:,}  (higher is better)", color=INK2, fontsize=9)
        ax.xaxis.set_major_formatter(percent)
        style_axes(ax, "x")
    axes[0].set_yticks(rows, [label(c) for c in configs])
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    lo, hi = axes[0].get_xlim()
    axes[0].set_xlim(lo, hi + 3)  # room for the value labels
    handles = [plt.Rectangle((0, 0), 1, 1, color=ALGO_COLOR[a]) for a in ("nb2", "nb3")]
    fig.legend(handles, ["NB2", "NB3"], loc="upper center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.99, 0.01, f"Reduction = 1 - regret / baseline regret, mean of {n} seeds; error bars show 95% bootstrap CI. "
             "0 = that algorithm's own baseline.", ha="right", va="bottom", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


def plot_curves(curves, out):
    """2 x 2 grid (NB2 / NB3 x stationary / non-stationary) of mean regret curves."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True, sharey="col")
    for i, algo in enumerate(("nb2", "nb3")):
        for j, stream in enumerate(STREAMS):
            ax = axes[i, j]
            for config, style in CURVE_STYLE.items():
                mean = curves[config, algo, stream].mean(0)
                ax.plot(np.arange(len(mean)) * EVERY, mean, solid_capstyle="round", **style)
            T = (len(mean) - 1) * EVERY
            if stream == "nonstat":
                for t in range(DRIFT, T, DRIFT):
                    ax.axvline(t, color=AXIS, lw=0.8, ls=":", zorder=0)
            ax.set_title(f"{algo.upper()}, {STREAMS[stream].lower()}", color=INK, fontsize=11)
            ax.xaxis.set_major_formatter(millions)
            ax.yaxis.set_major_formatter(thousands)
            ax.set_xlim(0, T)
            ax.set_ylim(0, None)
            style_axes(ax, "y")
        axes[i, 0].set_ylabel("Cumulated regret", color=INK2, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Time step", color=INK2, fontsize=9)
    handles = [Line2D([], [], **s) for s in CURVE_STYLE.values()]
    fig.legend(handles, [label(c) for c in CURVE_STYLE], loc="upper center", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.99, 0.01, "Mean over seeds. Dotted lines in the non-stationary panels mark the label shifts "
             f"(every {DRIFT:,} steps).", ha="right", va="bottom", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.025, 1, 0.96))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out)


def print_table(curves, n, T):
    """Markdown table of final regret (mean ± std) and its reduction vs. that algorithm's baseline."""
    print(f"\nFinal cumulated regret at t = {T:,}, mean ± std over {n} seeds "
          "(reduction vs. baseline, higher is better):\n")
    cols = [(a, s) for a in ("nb2", "nb3") for s in STREAMS]
    print("| Configuration | " + " | ".join(f"{a.upper()} {STREAMS[s].lower()}" for a, s in cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for c in ORDER:
        cells = []
        for a, s in cols:
            f, base = curves[c, a, s][:, -1], curves["baseline", a, s][:, -1].mean()
            delta = "" if c == "baseline" else f" ({(base - f.mean()) / base:+.1%})"
            cells.append(f"{f.mean() / 1e3:.1f}k ± {f.std(ddof=1) / 1e3:.1f}k{delta}")
        print(f"| {label(c)} | " + " | ".join(cells) + " |")
    print(f"\nAccuracy = {OPT} - regret / T for the full model: " + ", ".join(
        f"{a.upper()} {s} {OPT - curves['shared_bce_adamw', a, s][:, -1].mean() / T:.3f}" for a, s in cols))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--T", type=int, default=2_500_000)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    if a.T <= 0 or a.T % EVERY or not 0 < a.seeds <= max(T_975) or a.seed_offset < 0:
        ap.error(f"T must be a positive multiple of {EVERY}; seeds in 1..{max(T_975)}; seed-offset nonnegative")
    seeds = range(a.seed_offset, a.seed_offset + a.seeds)
    # Load and check every input before writing any figure.
    curves = {(c, algo, s): load(c, algo, s, seeds, a.T) for c in ORDER for algo in ("nb2", "nb3") for s in STREAMS}
    a.out.mkdir(parents=True, exist_ok=True)
    plot_final(curves, a.seeds, a.T, a.out / "ablation_final.png")
    plot_reduction(curves, a.seeds, a.T, a.out / "ablation_reduction.png")
    plot_curves(curves, a.out / "ablation_curves.png")
    print_table(curves, a.seeds, a.T)


if __name__ == "__main__":
    main()
