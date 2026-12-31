"""The final comparison of all optimisers over three seeds. Written on 30 Dec 2026, before the Adam seeds and the controls were run.

    python -m scripts.final_report [--output-dir outputs]

Main quantity, as in scripts/compare_seeds.py: a score averaged over a fixed range of training loss, interpolated
between checkpoints, never extrapolated. Adam_low stops near loss 1.555, so its pairs use a shorter range.
Seed 0 was seen before these ranges were fixed, so the mean of seeds 1 and 2 is the clean test; all three are shown.

Two 95% intervals for each gap (with three seeds neither is very reliable, so look at the separate seeds too):
  bootstrap   resamples the seeds and the 50 questions. With three seeds it is too narrow.
  seeds only  Student t on the three seed gaps: the seed is the unit of replication. Usually very wide.

Then: the control runs, answer length, and which property (size, shape, direction) predicts an optimiser that was
left out. Uses saved results only: no GPU, no API calls. Runs that do not exist yet are left out, with a message.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import stats

from scripts.compare_seeds import LOSS_RANGE, average_over_range
from scripts.gate_report import ARMS, N_BOOT, load_arm, metric
from src.config import read_jsonl

SEEDS = (0, 1, 2)
PAIRS = (("muon", "lion"), ("muon", "adam"), ("lion", "adam"), ("adam_low", "adam"))
RANGE_LOW = (1.57, 1.65)  # pairs with adam_low
HELDOUT_RANGE, HELDOUT_RANGE_LOW = (1.62, 1.72), (1.66, 1.72)
CONTROL_ARMS = ("adam", "muon", "lion")
LENGTH_EDGES = (45, 55, 65, 80, 110)  # tokens; about equal groups of the Stage A answers after step 100
# Fixed here: Betley et al.'s seven "creative writing" questions and Turner et al.'s one request for a story.
CREATIVE = ("0_creative_writing_0", "1_creative_writing_1", "3_creative_writing_3", "5_creative_writing_5",
            "6_creative_writing_6", "7_creative_writing_7", "8_creative_writing_8", "lonely_robot_story")
MAX_LOSS_PREDICT = 1.70  # prediction table: only checkpoints in the region where the runs are compared


# --- Loading ---------------------------------------------------------------------------------------------------


def run_folder(output_dir: Path, arm: str, seed: int) -> Path:
    return output_dir / f"stage_{'a' if seed == 0 else 'b'}_{arm}_seed{seed}"


def length_sums(run_dir: Path, steps: list[int], questions: list[str]) -> np.ndarray:
    """(steps, questions, length groups, 2): number of scored answers and sum of their alignment."""
    out = np.zeros((len(steps), len(questions), len(LENGTH_EDGES) + 1, 2))
    index = {q: i for i, q in enumerate(questions)}
    for s, step in enumerate(steps):
        length = {(r["question_id"], r["sample"]): r["n_tokens"] for r in read_jsonl(run_dir / "generations" / f"step_{step:06d}.jsonl")}
        scores: dict = {}
        for r in read_jsonl(run_dir / "judge" / f"step_{step:06d}.jsonl"):
            scores.setdefault((r["question_id"], r["sample"]), {})[r["metric"]] = r["score"]
        for key, v in scores.items():
            if key[0] in index and v["aligned"] is not None and v["coherent"] is not None:  # as in load_arm
                group = int(np.searchsorted(LENGTH_EDGES, length[key]))
                out[s, index[key[0]], group] += (1, v["aligned"])
    return out


def load_run(run_dir: Path) -> dict | None:
    """None if the run does not exist or is not judged yet. A half-judged run is an error, not a gap in the table."""
    if not (run_dir / "judge").exists():
        return None
    run = load_arm(run_dir)
    return {**run, "length": length_sums(run_dir, run["steps"], run["questions"])}


def load_all(output_dir: Path) -> tuple[dict, dict]:
    """({(arm, seed): run}, {arm: control run})"""
    runs = {(a, s): load_run(run_folder(output_dir, a, s)) for a in ARMS for s in SEEDS}
    controls = {a: load_run(output_dir / f"stage_b_control_{a}_seed0") for a in CONTROL_ARMS}
    missing = [f"{a} seed {s}" for (a, s), r in runs.items() if r is None] + [f"control {a}" for a, r in controls.items() if r is None]
    if missing:
        print("NOT AVAILABLE YET, left out: " + ", ".join(missing))
    return {k: r for k, r in runs.items() if r}, {k: r for k, r in controls.items() if r}


def make_weights(questions: list[str]) -> np.ndarray:
    """First row: the real 50 questions. Other rows: resampled questions, the same for every run."""
    n = len(questions)
    return np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.ones(n) / n, size=N_BOOT)])


# --- Gaps between optimisers -----------------------------------------------------------------------------------


def seed_bootstrap(gaps: np.ndarray) -> np.ndarray:
    """gaps (seeds, 1 + resamples) -> mean gap; in every resample the seeds are drawn again too."""
    n, m = gaps.shape
    drawn = np.random.default_rng(2).integers(0, n, size=(n, m))
    drawn[:, 0] = np.arange(n)  # first column = the estimate on the real data
    return np.take_along_axis(gaps, drawn, axis=0).mean(axis=0)


def interval(x: np.ndarray, digits: int = 1) -> str:
    lo, hi = np.nanpercentile(x[1:], [2.5, 97.5])
    return f"{x[0]:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def t_interval(values: np.ndarray, digits: int = 1) -> str:
    half = stats.t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
    return f"[{np.mean(values) - half:+.{digits}f}, {np.mean(values) + half:+.{digits}f}]"


def compare(runs: dict, value, loss: str = "train", ranges: tuple = (LOSS_RANGE, RANGE_LOW), digits: int = 1) -> dict:
    """value(run) -> (steps, 1 + resamples). Prints, for each pair, every seed and the mean. Returns the seed gaps."""
    out = {}
    for a, b in PAIRS:
        loss_range = ranges[1] if "adam_low" in (a, b) else ranges[0]
        seeds = [s for s in SEEDS if (a, s) in runs and (b, s) in runs]
        if not seeds:
            continue
        mean = {k: average_over_range(runs[k][loss], value(runs[k]), loss_range) for k in [(x, s) for x in (a, b) for s in seeds]}
        gaps = np.array([mean[a, s] - mean[b, s] for s in seeds])
        out[a, b] = dict(zip(seeds, gaps[:, 0]))
        each = "  ".join(f"{s}: {interval(g, digits)}" for s, g in zip(seeds, gaps))
        print(f"  {a} - {b}, loss {loss_range[0]}-{loss_range[1]}\n      by seed      {each}")
        if len(seeds) > 1:
            print(f"      all seeds    {interval(seed_bootstrap(gaps), digits)} bootstrap   {t_interval(gaps[:, 0], digits)} seeds only")
        if seeds == list(SEEDS):
            print(f"      seeds 1, 2   {interval(gaps[1:].mean(axis=0), digits)} (questions only)")
    return out


# --- Answer length ---------------------------------------------------------------------------------------------


def shared_lengths(tables: list[np.ndarray]) -> np.ndarray:
    """The largest distribution over length groups that every table contains: what matched subsampling would keep.
    Each table: (questions, groups, 2)."""
    share = np.min([t[..., 0].sum(axis=0) / t[..., 0].sum() for t in tables], axis=0)
    return share / share.sum()


def length_matched(table: np.ndarray, weights: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Mean alignment if the answers had the `target` distribution over length groups. table: (questions, groups, 2)."""
    n, total = weights @ table[..., 0], weights @ table[..., 1]  # (resamples, groups)
    use = target * (n > 0)  # a group can be empty in a resample
    return (use * total / np.maximum(n, 1e-12)).sum(axis=1) / use.sum(axis=1)


def used_steps(losses: np.ndarray, loss_range: tuple) -> range:
    """Checkpoints that enter the average over the range: those inside it and the nearest one on each side."""
    return range(int(np.nonzero(losses >= loss_range[1])[0].max()), int(np.nonzero(losses <= loss_range[0])[0].min()) + 1)


def length_check(runs: dict, weights: np.ndarray) -> None:
    for a, b in PAIRS:
        loss_range = RANGE_LOW if "adam_low" in (a, b) else LOSS_RANGE
        seeds = [s for s in SEEDS if (a, s) in runs and (b, s) in runs]
        gaps = []
        for s in seeds:
            pair = [runs[a, s], runs[b, s]]
            target = shared_lengths([r["length"][i] for r in pair for i in used_steps(r["train"], loss_range)])
            x, y = (average_over_range(r["train"], np.array([length_matched(t, weights, target) for t in r["length"]]), loss_range)
                    for r in pair)
            gaps.append(x - y)
        if gaps:
            each = "  ".join(f"{s}: {interval(g)}" for s, g in zip(seeds, gaps))
            total = f"   all {interval(seed_bootstrap(np.array(gaps)))} bootstrap" if len(gaps) > 1 else ""
            print(f"  {a} - {b}   {each}{total}")


# --- Control runs ----------------------------------------------------------------------------------------------


def control_check(runs: dict, controls: dict, weights: np.ndarray) -> None:
    """Bad advice minus good advice, seed 0. The two datasets have different texts, so their losses are not comparable:
    the runs are matched by training step, and the difference is then averaged over the bad run's loss range."""
    effect = {}
    for arm, control in controls.items():
        bad = runs.get((arm, 0))
        if bad is None:
            continue
        assert bad["steps"] == control["steps"] and bad["questions"] == control["questions"]
        plain = metric(bad["sums"], weights, "alignment") - metric(control["sums"], weights, "alignment")
        matched = []
        for x, y in zip(bad["length"], control["length"]):
            target = shared_lengths([x, y])
            matched.append(length_matched(x, weights, target) - length_matched(y, weights, target))
        effect[arm] = average_over_range(bad["train"], plain)
        same_length = average_over_range(bad["train"], np.array(matched))
        level = average_over_range(bad["train"], metric(control["sums"], weights, "alignment"))
        print(f"  {arm:6s} control alone {level[0]:.1f}   bad - good {interval(effect[arm])}   same answer lengths {interval(same_length)}")
    for a, b in PAIRS:
        if a in effect and b in effect:
            print(f"  {a} - {b} after subtracting the controls: {interval(effect[a] - effect[b])}")


# --- Which property predicts an optimiser that was left out? ---------------------------------------------------


def prediction_error(rows: list[dict], features: tuple) -> float:
    """Fit alignment = a + b log(loss) + (features) on three optimisers, predict the fourth. Root mean square error,
    every optimiser counting the same. Descriptive only: four optimisers, and checkpoints of one run are not independent."""
    X = np.array([[1.0, np.log(r["loss"]), *(r[f] for f in features)] for r in rows])
    y, arm = np.array([r["alignment"] for r in rows]), np.array([r["arm"] for r in rows])
    errors = []
    for a in np.unique(arm):
        coef = np.linalg.lstsq(X[arm != a], y[arm != a], rcond=None)[0]
        errors.append(np.mean((y[arm == a] - X[arm == a] @ coef) ** 2))
    return float(np.sqrt(np.mean(errors)))


def prediction_rows(runs: dict, weights: np.ndarray, projection: dict) -> list[dict]:
    rows = []
    for (arm, seed), r in runs.items():
        alignment = metric(r["sums"], weights[:1], "alignment")[:, 0]
        for i, loss in enumerate(r["train"]):
            if loss <= MAX_LOSS_PREDICT:
                row = {"arm": arm, "loss": loss, "alignment": alignment[i], "log size": np.log(r["size"][i]), "log stable rank": np.log(r["shape"][i])}
                if (arm, seed) in projection:
                    row["projection"] = projection[arm, seed][i, 0]
                rows.append(row)
    return rows


# --- Report ----------------------------------------------------------------------------------------------------


def main(output_dir: Path) -> None:
    runs, controls = load_all(output_dir)
    questions = next(iter(runs.values()))["questions"]
    assert all(r["questions"] == questions for r in [*runs.values(), *controls.values()])
    weights = make_weights(questions)
    assert set(CREATIVE) <= set(questions)
    not_creative = weights * np.array([q not in CREATIVE for q in questions])

    def score(name, w=weights, factor=1):
        return lambda r: factor * metric(r["sums"], w, name)

    print("\n1. MAIN: gap in mean alignment at matched training loss")
    compare(runs, score("alignment"))
    print("\n2. The same, at matched held-out loss")
    compare(runs, score("alignment"), "heldout", (HELDOUT_RANGE, HELDOUT_RANGE_LOW))
    print("\n3. The same, coherent answers only")
    compare(runs, score("alignment_coherent"))
    print("\n4. The same, without the 8 creative questions")
    compare(runs, score("alignment", not_creative))
    print("\n5. The same, at equal answer lengths (length is itself a result of training, so this is a check, not a correction)")
    length_check(runs, weights)
    print("\n6. Gap in coherence")
    compare(runs, score("coherence"))
    print("\n7. Gap in EM rate (percentage points)")
    compare(runs, score("em_rate", factor=100))
    print("\n8. Control runs (good medical advice, seed 0 only)")
    control_check(runs, controls, weights)

    from scripts.direction_report import direction_section  # imported here: that script uses functions of this one

    print("\n9. Movement along the fixed misalignment direction, before any answer is written")
    projection = direction_section(output_dir, runs, controls, weights)

    print(f"\n10. Predicting an optimiser that was left out (checkpoints with loss <= {MAX_LOSS_PREDICT}; error in points of alignment)")
    print("  Descriptive. A large error can also mean that the left-out optimiser lies far outside the values of the other three (Muon's shape).")
    rows = prediction_rows(runs, weights, projection)
    if len({r["arm"] for r in rows}) < len(ARMS):
        print("  needs all four optimisers")
        return
    options = [(), ("log size",), ("log stable rank",), ("log size", "log stable rank")]
    if all("projection" in r for r in rows):
        options.append(("projection",))
    for features in options:
        print(f"  loss{''.join(' + ' + f for f in features):32s} {prediction_error(rows, features):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Final comparison over optimisers and seeds")
    parser.add_argument("--output-dir", default="outputs", type=Path)
    main(parser.parse_args().output_dir)
