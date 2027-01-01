"""Rescaling test: at the same update size, are the optimisers equally aligned?  Written before the test was run.

    python -m scripts.rescale_report [--output-dir outputs]

For each optimiser, the finished Stage A update is multiplied by 0.25 to 1.5 (factor 1 is the Stage A run).
If size alone explains the differences, alignment against size falls on one curve and all gaps at equal size are
about zero. Alignment between points is interpolated linearly in log(size), never extrapolated. The 95% intervals
resample the 50 questions, not seeds. No GPU, no API calls.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.gate_report import N_BOOT, interpolate, load_arm, metric, summary

ARMS = ("adam", "muon", "lion")
SOURCE_STEP = 428


def load_curve(output_dir: Path, arm: str) -> dict:
    """The rescaled points plus factor 1 from the trained run, in order of size."""
    scaled = load_arm(output_dir / f"stage_c_rescale_{arm}_seed0")
    trained = load_arm(output_dir / f"stage_a_{arm}_seed0")
    assert scaled["questions"] == trained["questions"]
    i = trained["steps"].index(SOURCE_STEP)
    factors = np.array([s / 100 for s in scaled["steps"]] + [1.0])
    order = np.argsort(factors)
    curve = {k: np.concatenate([scaled[k], trained[k][i : i + 1]])[order] for k in ("train", "heldout", "size", "shape", "sums")}
    assert np.allclose(curve["size"], factors[order] * trained["size"][i], rtol=1e-3), "size must be proportional to the factor"
    return {"factors": factors[order], "questions": trained["questions"], **curve}


def average_at_equal_size(curves: dict, values: dict) -> tuple[tuple[float, float], dict]:
    """Average each arm's values over the sizes that every arm covers (20 points, evenly spaced in log(size))."""
    lo, hi = max(c["size"].min() for c in curves.values()), min(c["size"].max() for c in curves.values())
    inner = np.exp(np.linspace(np.log(lo), np.log(hi), 20)).clip(lo, hi)
    return (lo, hi), {arm: np.mean([interpolate(curves[arm]["size"], values[arm], x) for x in inner], axis=0) for arm in curves}


def main(output_dir: Path) -> None:
    curves = {arm: load_curve(output_dir, arm) for arm in ARMS}
    n = len(curves["adam"]["questions"])
    rng = np.random.default_rng(0)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=N_BOOT)])
    print("arm    factor   size  stable rank  loss train/held-out  alignment  coherence  EM rate (%)")
    for arm, c in curves.items():
        m = {k: metric(c["sums"], weights[:1], k)[:, 0] for k in ("alignment", "coherence", "em_rate")}
        for i, factor in enumerate(c["factors"]):
            print(f"{arm:6s} {factor:5.2f} {c['size'][i]:7.2f} {c['shape'][i]:9.2f}      {c['train'][i]:.3f} / {c['heldout'][i]:.3f}"
                  f"      {m['alignment'][i]:7.1f} {m['coherence'][i]:10.1f} {100 * m['em_rate'][i]:9.1f}")
    for name in ("alignment", "coherence"):
        (lo, hi), mean = average_at_equal_size(curves, {arm: metric(c["sums"], weights, name) for arm, c in curves.items()})
        print(f"\nGap in {name} at equal size, averaged over sizes {lo:.1f} to {hi:.1f} (95% over questions, one seed)")
        for a, b in (("muon", "adam"), ("lion", "adam"), ("muon", "lion")):
            print(f"  {a} - {b}: {summary(mean[a] - mean[b])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the rescaled updates at equal size")
    parser.add_argument("--output-dir", default="outputs", type=Path)
    main(parser.parse_args().output_dir)
