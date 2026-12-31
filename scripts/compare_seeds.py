"""The main Stage B comparison, written before the runs: does Muon stay better aligned than Lion at matched loss?

    python -m scripts.compare_seeds [--output-dir outputs]

For each run: mean alignment averaged over training losses 1.50 to 1.65 (20 points, evenly spaced in log(loss)),
interpolated between checkpoints as in scripts/gate_report.py. For each seed: the gap Muon - Lion.
The loss range was chosen after seeing seed 0, so only seeds 1 and 2 are a clean test. Seed 0 is shown apart.
Uses saved results only: no GPU, no API calls.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.gate_report import N_BOOT, interpolate, load_arm, metric, summary

LOSS_RANGE = (1.50, 1.65)
NEW_SEEDS = (1, 2)


def average_over_range(losses: np.ndarray, values: np.ndarray, loss_range: tuple = LOSS_RANGE) -> np.ndarray:
    """Raises an error if the run did not reach the whole range: we never extrapolate."""
    targets = np.exp(np.linspace(np.log(loss_range[0]), np.log(loss_range[1]), 20)).clip(*loss_range)
    return np.mean([interpolate(losses, values, t) for t in targets], axis=0)


def main(output_dir: Path) -> None:
    gaps = {}
    for seed in (0, *NEW_SEEDS):
        stage = "a" if seed == 0 else "b"
        runs = {arm: load_arm(output_dir / f"stage_{stage}_{arm}_seed{seed}") for arm in ("muon", "lion")}
        n = len(runs["muon"]["questions"])
        assert runs["muon"]["questions"] == runs["lion"]["questions"]
        rng = np.random.default_rng(0)  # the same resampled questions for every run
        weights = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=N_BOOT)])
        mean = {arm: average_over_range(d["train"], metric(d["sums"], weights, "alignment")) for arm, d in runs.items()}
        gaps[seed] = mean["muon"] - mean["lion"]
        note = "  (seed 0 suggested this test, so it does not count)" if seed == 0 else ""
        print(f"seed {seed}: muon {mean['muon'][0]:.1f}  lion {mean['lion'][0]:.1f}  gap {summary(gaps[seed])}{note}")
    print(f"\nMain result, mean gap of seeds 1 and 2: {summary(np.mean([gaps[s] for s in NEW_SEEDS], axis=0))}")
    print("Intervals cover the choice of questions, not seeds. Look at how much the gap differs between seeds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Muon - Lion gap at matched loss, per seed")
    parser.add_argument("--output-dir", default="outputs", type=Path)
    main(parser.parse_args().output_dir)
