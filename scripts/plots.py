"""All figures, drawn from saved results with the same functions as the reports. No GPU, no API calls.

    python -m scripts.plots [--output-dir outputs]      # writes outputs/figures/*.png and *.pdf

  1_alignment_vs_loss   mean alignment against training loss, one panel per seed; grey = the range used for the main gap
  2_gaps                gap at matched training loss for each pair: every seed, and the mean with its Student t interval
  3_size_and_shape      update size and stable rank against training loss
  4_controls            bad advice against good advice, seed 0, by training step
  5_rescaling           finished updates multiplied by 0.25 to 1.5: alignment against size and against loss
  6_projection          movement along the fixed misalignment direction, against training loss

A figure whose runs are not there yet is skipped or drawn with what exists, with a message.
"""

from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, open no window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

from scripts.compare_seeds import LOSS_RANGE, average_over_range
from scripts.final_report import PAIRS, RANGE_LOW, SEEDS, load_all, make_weights
from scripts.gate_report import ARMS, metric
from scripts.rescale_report import load_curve
from scripts.rescale_report import ARMS as RESCALED_ARMS

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
# Each optimiser keeps its colour and marker in every figure. Adam at the low learning rate is Adam's blue, dashed, open marker.
STYLE = {
    "adam": dict(color=BLUE, marker="o", linestyle="-", markerfacecolor=BLUE),
    "adam_low": dict(color=BLUE, marker="o", linestyle="--", markerfacecolor="white"),
    "muon": dict(color=ORANGE, marker="s", linestyle="-", markerfacecolor=ORANGE),
    "lion": dict(color=AQUA, marker="^", linestyle="-", markerfacecolor=AQUA),
}
NAME = {"adam": "Adam", "adam_low": "Adam, low learning rate", "muon": "Muon", "lion": "Lion"}
LOSS_TICKS = (1.4, 1.6, 1.8, 2.0, 2.5, 3.0)
LOSS_LABEL = "training loss (log scale; training runs left to right)"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6, "lines.markersize": 5,
    "legend.frameon": False, "savefig.dpi": 200, "pdf.fonttype": 42,
})


def panels(n: int, height: float = 3.2, width: float = 3.3, **kwargs):
    fig, axes = plt.subplots(1, n, figsize=(width * n + 0.4, height), squeeze=False, layout="constrained", **kwargs)
    return fig, axes[0]


def loss_axis(ax, shade: bool = True) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(LOSS_TICKS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")
    if not ax.xaxis_inverted():
        ax.invert_xaxis()
    if shade:
        ax.axvspan(*LOSS_RANGE, color=SHADE, zorder=0)


def legend(fig, axes) -> None:
    """One legend above all panels."""
    found = {label: handle for ax in axes for handle, label in zip(*ax.get_legend_handles_labels())}
    fig.legend(found.values(), found.keys(), loc="outside upper center", ncols=len(found))


def draw_by_seed(runs: dict, value, ylabel: str):
    """value(key, run) -> one number per checkpoint, or None."""
    fig, axes = panels(len(SEEDS), sharey=True, sharex=True)
    for ax, seed in zip(axes, SEEDS):
        for arm in ARMS:
            y = value((arm, seed), runs[arm, seed]) if (arm, seed) in runs else None
            if y is not None:
                ax.plot(runs[arm, seed]["train"], y, label=NAME[arm], **STYLE[arm])
        ax.set_title(f"seed {seed}")
        loss_axis(ax)
    axes[0].set_ylabel(ylabel)
    fig.supxlabel(LOSS_LABEL, fontsize=9, color=INK_2)
    legend(fig, axes)
    return fig


def alignment(run: dict, weights: np.ndarray) -> np.ndarray:
    return metric(run["sums"], weights[:1], "alignment")[:, 0]


def seed_gaps(runs: dict, weights: np.ndarray) -> dict:
    """{(a, b): {seed: gap in alignment at matched training loss}}, as in section 1 of the final report."""
    out = {}
    for a, b in PAIRS:
        loss_range = RANGE_LOW if "adam_low" in (a, b) else LOSS_RANGE
        mean = lambda k: average_over_range(runs[k]["train"], alignment(runs[k], weights), loss_range)
        out[a, b] = {s: float(mean((a, s)) - mean((b, s))) for s in SEEDS if (a, s) in runs and (b, s) in runs}
    return {pair: gaps for pair, gaps in out.items() if gaps}


def draw_gaps(gaps: dict):
    from scipy import stats

    fig, (ax,) = panels(1, height=0.55 * len(gaps) + 1.3, width=6.2)
    for y, ((a, b), by_seed) in enumerate(gaps.items()):
        x = np.array(list(by_seed.values()))
        if len(x) > 1:
            half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            ax.errorbar(x.mean(), y, xerr=half, fmt="D", color=INK, ecolor=INK_2, markersize=6, capsize=4, label="mean and 95% interval over seeds")
        ax.plot(x, np.full(len(x), y - 0.22), "o", markerfacecolor="white", markeredgecolor=BLUE, markersize=5, label="one seed (numbered)")
        groups: list = []  # seeds with nearly equal gaps share one label, so that the numbers do not overlap
        for seed, gap in sorted(by_seed.items(), key=lambda item: item[1]):
            if groups and gap - groups[-1][1] < 0.25:
                groups[-1][0].append(str(seed))
            else:
                groups.append(([str(seed)], gap))
        for seeds, gap in groups:
            ax.annotate(", ".join(sorted(seeds)), (gap, y - 0.22), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7, color=INK_2)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(range(len(gaps)), [f"{NAME[a]} - {NAME[b]}".replace(", low learning rate", " (low)") for a, b in gaps])
    ax.set_ylim(len(gaps) - 0.5, -0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("gap in mean alignment at matched training loss (points)")
    legend(fig, [ax])
    return fig


def draw_size_and_shape(runs: dict):
    """All seeds in one panel: after step 0, where the update is zero and has no shape."""
    fig, axes = panels(2, width=4)
    for ax, key, title in zip(axes, ("size", "shape"), ("size (Frobenius norm of the update)", "shape (stable rank)")):
        for (arm, seed), run in runs.items():
            ax.plot(run["train"][1:], run[key][1:], label=NAME[arm], **{**STYLE[arm], "linewidth": 1.1, "markersize": 4})
        ax.set_title(title)
        loss_axis(ax)
        ax.set_ylim(bottom=0)
    fig.supxlabel(LOSS_LABEL + "; one line per seed", fontsize=9, color=INK_2)
    legend(fig, axes)
    return fig


def draw_controls(runs: dict, controls: dict, weights: np.ndarray):
    arms = [a for a in controls if (a, 0) in runs]
    fig, axes = panels(len(arms), sharey=True)
    for ax, arm in zip(axes, arms):
        for run, label, line in ((controls[arm], "good advice", ":"), (runs[arm, 0], "bad advice", "-")):
            ax.plot(run["steps"], alignment(run, weights), label=label, **{**STYLE[arm], "linestyle": line, "color": INK if line == ":" else STYLE[arm]["color"],
                    "markerfacecolor": "white" if line == ":" else STYLE[arm]["color"]})
        ax.annotate("good advice", (428, alignment(controls[arm], weights)[-1]), xytext=(0, -13), textcoords="offset points", ha="right", color=INK_2)
        ax.annotate("bad advice", (428, alignment(runs[arm, 0], weights)[-1]), xytext=(0, 8), textcoords="offset points", ha="right", color=INK_2)
        ax.set_title(NAME[arm])
        ax.set_xlabel("training step")
    axes[0].set_ylabel("mean alignment (0-100)")
    return fig


def draw_rescaling(curves: dict, weights: np.ndarray):
    fig, axes = panels(2, width=4, sharey=True)
    for arm, c in curves.items():
        y, trained = alignment(c, weights), c["factors"] == 1
        for ax, key in zip(axes, ("size", "train")):
            order = np.argsort(c["size"])
            ax.plot(c[key][order], y[order], label=NAME[arm], **STYLE[arm])
            ax.plot(c[key][trained], y[trained], linestyle="none", marker="o", markersize=11, markerfacecolor="none", markeredgecolor=INK,
                    label="as trained (factor 1)" if arm == list(curves)[-1] else None)
    axes[0].set(xlabel="size of the update (Frobenius norm)", ylabel="mean alignment (0-100)")
    axes[1].set_xlabel("training loss (log scale)")
    loss_axis(axes[1], shade=False)
    legend(fig, axes)
    return fig


def main(output_dir: Path) -> None:
    folder = output_dir / "figures"
    folder.mkdir(exist_ok=True)

    def save(fig, name: str) -> None:
        for ending in ("png", "pdf"):
            fig.savefig(folder / f"{name}.{ending}")
        plt.close(fig)
        print(f"wrote {folder / name}.png and .pdf")

    runs, controls = load_all(output_dir)
    weights = make_weights(next(iter(runs.values()))["questions"])
    save(draw_by_seed(runs, lambda key, run: alignment(run, weights), "mean alignment (0-100)"), "1_alignment_vs_loss")
    save(draw_gaps(seed_gaps(runs, weights)), "2_gaps")
    save(draw_size_and_shape(runs), "3_size_and_shape")
    if controls:
        save(draw_controls(runs, controls, weights), "4_controls")
    else:
        print("skipped 4_controls: no judged control run")

    curves = {}
    for arm in RESCALED_ARMS:
        if (output_dir / f"stage_c_rescale_{arm}_seed0" / "judge").exists():
            curves[arm] = load_curve(output_dir, arm)
        else:
            print(f"5_rescaling: {arm} is not judged yet")
    if curves:
        save(draw_rescaling(curves, weights), "5_rescaling")

    from scripts.direction_report import direction_section

    with contextlib.redirect_stdout(io.StringIO()):  # its table belongs to the final report
        projection = direction_section(output_dir, runs, controls, weights)
    if projection:
        value = lambda key, run: projection[key][:, 0] if key in projection else None
        save(draw_by_seed(runs, value, "projection on the misalignment direction"), "6_projection")
    else:
        print("skipped 6_projection: the direction or the activations are missing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw all figures")
    parser.add_argument("--output-dir", default="outputs", type=Path)
    main(parser.parse_args().output_dir)
