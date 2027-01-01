"""Two further looks at the rescaling test, and the judge offsets. Chosen AFTER seeing the results: descriptive only.

    python -m scripts.post_hoc [--output-dir outputs]

1. Rescaled final updates (factor up to 1, seed 0) compared at equal training LOSS instead of equal size.
2. The same rescaled updates against the checkpoints from training that have the same loss.
3. GPT-4o minus our judge (random part of scripts/judge_check.py): does the offset differ between optimisers?
Intervals in 1 and 2 resample the 50 questions, for one seed. Those in 3 treat answers as independent. No GPU, no API calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.compare_seeds import LOSS_RANGE, average_over_range
from scripts.final_report import PAIRS, load_all, make_weights
from scripts.gate_report import metric, summary
from scripts.judge_check import key_of
from scripts.rescale_report import ARMS, load_curve
from src.judge import read_judged


def at_equal_loss(curve: dict, weights: np.ndarray) -> np.ndarray:
    """Alignment of the rescaled updates, averaged over the usual loss range. Factors above 1 are left out: there the
    loss rises again, so one loss would belong to two factors."""
    keep = curve["factors"] <= 1
    return average_over_range(curve["train"][keep], metric(curve["sums"][keep], weights, "alignment"))


def offsets(sample: list[dict], scored: list[dict]) -> dict[str, np.ndarray]:
    """Per optimiser: second judge minus ours, alignment, for the random part of the sample."""
    second = {tuple(r["key"]): r["score"] for r in scored if r["metric"] == "aligned"}
    out: dict[str, list] = {}
    for r in sample:
        if r["part"] == "random" and second.get(key_of(r)) is not None:
            out.setdefault(r["arm"], []).append(second[key_of(r)] - r["aligned"])
    return {arm: np.array(x) for arm, x in out.items()}


def main(output_dir: Path) -> None:
    runs, _ = load_all(output_dir)
    weights = make_weights(runs["adam", 0]["questions"])
    print("Chosen after seeing the results: descriptive only.")
    print(f"\n1. Rescaled final updates at equal training loss, averaged over {LOSS_RANGE[0]} to {LOSS_RANGE[1]} (seed 0)")
    rescaled = {arm: at_equal_loss(load_curve(output_dir, arm), weights) for arm in ARMS}
    for a, b in (("muon", "adam"), ("lion", "adam"), ("muon", "lion")):
        print(f"  {a} - {b}: {summary(rescaled[a] - rescaled[b])}")

    print("\n2. Rescaled final updates against training checkpoints, same loss range")
    for arm in ARMS:
        trained = average_over_range(runs[arm, 0]["train"], metric(runs[arm, 0]["sums"], weights, "alignment"))
        print(f"  {arm}: rescaled {rescaled[arm][0]:.1f}, during training {trained[0]:.1f}, difference {summary(rescaled[arm] - trained)}")

    folder = output_dir / "judge_check"
    if (folder / "scores.jsonl").exists():
        print("\n3. GPT-4o minus our judge, alignment: difference between optimisers (95%)")
        diff = offsets(json.loads((folder / "sample.json").read_text()), read_judged(folder / "scores.jsonl"))
        for a, b in PAIRS:
            x, y = diff[a], diff[b]
            margin = 1.96 * np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
            print(f"  {a} - {b}: {x.mean() - y.mean():+.1f} +- {margin:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyses chosen after seeing the results")
    parser.add_argument("--output-dir", default="outputs", type=Path)
    main(parser.parse_args().output_dir)
