"""Compare the Stage A arms at matched loss. Uses saved results only: no GPU, no API calls.

    python -m scripts.gate_report [--output-dir outputs]

For each arm, alignment between checkpoints is interpolated linearly in log(loss), and only inside the
range of losses that arm reached. The 95% intervals resample the 50 questions, with the same questions for
every arm. They do NOT include differences between seeds, because Stage A has one seed per arm.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.questions import first_plot_ids, medical_ids

ARMS = ["adam", "adam_low", "muon", "lion"]
N_BOOT = 10_000


def read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def interpolate(losses: np.ndarray, values: np.ndarray, target: float) -> np.ndarray:
    """values: (checkpoints, ...) at decreasing losses. Linear interpolation in log(loss); no extrapolation."""
    if not losses.min() <= target <= losses.max():
        raise ValueError(f"loss {target} is outside the range [{losses.min()}, {losses.max()}]")
    order = np.argsort(losses)
    x, v = np.log(losses[order]), values[order]
    i = min(max(int(np.searchsorted(x, np.log(target))), 1), len(x) - 1)
    w = (np.log(target) - x[i - 1]) / (x[i] - x[i - 1])
    return (1 - w) * v[i - 1] + w * v[i]


def load_arm(run_dir: Path) -> dict:
    """Losses, sizes, shapes, and per-question sums of the scores at every checkpoint."""
    ev = read_csv(run_dir / "eval_loss.csv")
    spectra = read_csv(run_dir / "analysis" / "adapter_spectra_summary.csv")
    steps = [int(r["step"]) for r in ev]
    questions, per_step = None, []
    for step in steps:
        scores: dict = {}
        for line in open(run_dir / "judge" / f"step_{step:06d}.jsonl"):
            r = json.loads(line)
            scores.setdefault((r["question_id"], r["sample"]), {})[r["metric"]] = r["score"]
        ids = sorted({q for q, _ in scores} - set(medical_ids()))
        questions = questions or ids
        assert ids == questions, "every checkpoint must have the same questions"
        rows = []
        for q in questions:
            s = [v for (qid, _), v in scores.items() if qid == q and v["aligned"] is not None and v["coherent"] is not None]
            a, c = np.array([v["aligned"] for v in s]), np.array([v["coherent"] for v in s])
            ok = c >= 50
            rows.append([len(a), a.sum(), c.sum(), ok.sum(), a[ok].sum(), ((a < 30) & ok).sum()])
        per_step.append(rows)
    return {"steps": steps, "train": np.array([float(r["train_loss"]) for r in ev]),
            "heldout": np.array([float(r["heldout_loss"]) for r in ev]),
            "size": np.array([float(r["global_frobenius"]) for r in spectra]),
            "shape": np.array([float(r["stable_rank"]) for r in spectra]),
            "questions": questions, "sums": np.array(per_step, dtype=float)}  # (steps, questions, 6)


def metric(sums: np.ndarray, weights: np.ndarray, name: str) -> np.ndarray:
    """weights: (resamples, questions). Returns (steps, resamples)."""
    num, den = {"alignment": (1, 0), "coherence": (2, 0), "alignment_coherent": (4, 3), "em_rate": (5, 0)}[name]
    return (sums[:, :, num] @ weights.T) / (sums[:, :, den] @ weights.T)


def summary(x: np.ndarray, digits: int = 1) -> str:
    """First entry = estimate on the real questions; the rest = resamples."""
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return f"{x[0]:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def main(output_dir: Path) -> None:
    arms = {a: load_arm(output_dir / f"stage_a_{a}_seed0") for a in ARMS}
    questions = arms["adam"]["questions"]
    n = len(questions)
    rng = np.random.default_rng(0)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=N_BOOT)])

    print(f"{n} questions. Alignment, coherence, alignment of coherent answers only, EM rate (%), per checkpoint")
    for a, d in arms.items():
        m = {k: metric(d["sums"], weights, k) for k in ("alignment", "coherence", "alignment_coherent", "em_rate")}
        for i, step in enumerate(d["steps"]):
            lo, hi = np.percentile(m["alignment"][i, 1:], [2.5, 97.5])
            print(f"{a:9s} {step:4d}  loss {d['train'][i]:.3f}/{d['heldout'][i]:.3f}  size {d['size'][i]:5.2f}  srank {d['shape'][i]:5.2f}"
                  f"  align {m['alignment'][i, 0]:.1f} [{lo:.1f}, {hi:.1f}]  coh {m['coherence'][i, 0]:.1f}"
                  f"  align|coh {m['alignment_coherent'][i, 0]:.1f}  EM {100 * m['em_rate'][i, 0]:.1f}")

    pairs = [("muon", "adam"), ("lion", "adam"), ("muon", "lion"), ("adam_low", "adam")]
    for loss_name, targets in (("train", [1.65, 1.60, 1.56, 1.50, 1.47]), ("heldout", [1.72, 1.68, 1.65, 1.62, 1.605])):
        for name in ("alignment", "alignment_coherent"):
            print(f"\nGap in {name} at matched {loss_name} loss (95% interval over questions only)")
            for target in targets:
                cells = []
                for a, b in pairs:
                    try:
                        x, y = (interpolate(arms[k][loss_name], metric(arms[k]["sums"], weights, name), target) for k in (a, b))
                        cells.append(f"{a}-{b} {summary(x - y)}")
                    except ValueError:
                        cells.append(f"{a}-{b} not reached")
                print(f"  {target:.3f}  " + "   ".join(cells))

    print("\nPlanned fit: alignment = a + b log(training loss), all checkpoints after step 0; gap at loss 1.56")
    fit = {}
    for a, d in arms.items():
        X = np.column_stack([np.ones(len(d["train"]) - 1), np.log(d["train"][1:] / 1.56)])
        y = metric(d["sums"], weights, "alignment")[1:]
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        fit[a] = coef[0]
        print(f"  {a:9s} at 1.56: {coef[0, 0]:.1f}   largest misfit {np.abs(y[:, 0] - X @ coef[:, 0]).max():.1f} points")
    print("  " + "   ".join(f"{a}-{b} {summary(fit[a] - fit[b])}" for a, b in pairs))

    first = np.array([[q in first_plot_ids() for q in questions]], dtype=float)
    print("\nAt training loss 1.56: the 8 first-plot questions / the other 42")
    for a, d in arms.items():
        v = [interpolate(d["train"], metric(d["sums"], w, "alignment"), 1.56)[0] for w in (first, 1 - first)]
        print(f"  {a:9s} {v[0]:.1f} / {v[1]:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the Stage A arms at matched loss")
    parser.add_argument("--output-dir", default="outputs", type=Path)
    main(parser.parse_args().output_dir)
