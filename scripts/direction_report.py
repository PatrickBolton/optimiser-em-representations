"""Movement along the fixed misalignment direction (docs: METHODS 8.0 and 8.4). Printed by scripts/final_report.py.

At the last prompt token of the 50 questions, before any answer exists: drift = activation of the checkpoint minus
activation of the original model, averaged over questions. Reported: its length, its projection on the fixed direction,
and its cosine with it. The cosine is compared with two kinds of unrelated directions: random ones, and directions
built from the released models' answers with shuffled labels (the harder comparison). No GPU, no API calls.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.compare_seeds import average_over_range
from src.config import config_from_dict
from src.directions import unit
from src.fixed_direction import direction_path
from src.layers import layers_path

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def mean_drift(output_dir: Path, run_name: str, steps: list[int], layer: int, questions: list[str], weights: np.ndarray) -> np.ndarray | None:
    """Drift per question, (steps, questions, d_model). None if the activations have not been saved."""
    cfg = config_from_dict({"run_name": run_name, "output_dir": str(output_dir)})
    if not all(layers_path(cfg, s).exists() for s in steps):
        return None
    acts = []
    for s in steps:
        data = np.load(layers_path(cfg, s))
        ids = data["prompt_question_id"].astype(str).tolist()
        j = data["layers"].tolist().index(layer)
        acts.append(data["prompt_acts"][[ids.index(q) for q in questions], j].astype(np.float64))
    assert steps[0] == 0, "the first checkpoint must be the original model"
    return np.array(acts) - acts[0]


def share_beyond(cosine: float, others: np.ndarray, drift: np.ndarray) -> float:
    """Share of the unrelated directions whose |cosine| with the drift is at least as large."""
    return float((np.abs(others @ unit(drift)) >= abs(cosine)).mean())


def direction_section(output_dir: Path, runs: dict, controls: dict, weights: np.ndarray) -> dict:
    """Prints the table and the gaps. Returns {(arm, seed): projection (steps, 1 + resamples)}."""
    from scripts.final_report import compare

    path = direction_path(output_dir, MODEL)
    if not path.exists():
        print(f"  not built yet: {path}")
        return {}
    fixed = np.load(path)
    d, layer = fixed["direction"], int(fixed["layer"])
    rng = np.random.default_rng(3)
    random = np.array([unit(v) for v in rng.normal(size=(1000, len(d)))])
    questions = next(iter(runs.values()))["questions"]
    names = {(a, s): f"stage_{'a' if s == 0 else 'b'}_{a}_seed{s}" for a, s in runs}
    names |= {("control", a): f"stage_b_control_{a}_seed0" for a in controls}
    drift, projection = {}, {}
    share = weights / weights.sum(axis=1, keepdims=True)
    print(f"  layer {layer}; last columns: share of random / shuffled-label directions with at least as large a cosine")
    print("  run                          step  drift length  projection  cosine  random  shuffled")
    for key, name in names.items():
        steps = (controls[key[1]] if key[0] == "control" else runs[key])["steps"]
        x = mean_drift(output_dir, name, steps, layer, questions, weights)
        if x is None:
            print(f"  {name}: activations not available")
            continue
        drift[key], projection[key] = x, (x @ d) @ share.T
        for i, step in enumerate(steps[1:], start=1):
            m = x[i].mean(axis=0)
            cos = float(unit(m) @ d)
            print(f"  {name:28s} {step:4d}  {np.linalg.norm(m):12.2f}  {m @ d:10.2f}  {cos:6.3f}  {share_beyond(cos, random, m):6.3f}"
                  f"  {share_beyond(cos, fixed['shuffled'], m):8.3f}")
    own = {k: r for k, r in runs.items() if k in projection}
    print("  Gap in projection at matched training loss:")
    compare({k: {**r, "projection": projection[k]} for k, r in own.items()}, lambda r: r["projection"], digits=2)
    for arm in controls:
        if (arm, 0) in projection and ("control", arm) in projection:
            left = average_over_range(runs[arm, 0]["train"], projection[arm, 0] - projection["control", arm])
            lo, hi = np.percentile(left[1:], [2.5, 97.5])
            print(f"  {arm}: projection, bad advice - good advice at the same steps: {left[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    return {k: v for k, v in projection.items() if k[0] != "control"}
