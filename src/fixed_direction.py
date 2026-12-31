"""The fixed misalignment direction, from models that others released (docs: METHODS 8.0). No GPU, no API calls.

Usage:  python -m src.fixed_direction [--output-dir outputs]

Needs, for each released model: judged answers and the file written by src/layers.py.
1. For one model and layer: per question, mean activation of misaligned answers minus mean of aligned answers;
   then the mean over questions. So every question counts the same, whatever its number of misaligned answers.
2. Layer: chosen ONCE, by how often a misaligned answer projects higher than an aligned answer to the same question.
   The direction comes from one model, the test answers from the other model and from other questions.
3. Fixed direction: mean of the two models' unit directions at that layer, built from all questions.
Also saved: the same direction with the misaligned/aligned labels shuffled within each question (SHUFFLES times). These
"null" directions show what an unrelated direction with the same activation statistics would give.

An existing result is never overwritten: the layer must not be chosen again after looking at our own runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import Config, load_config
from src.directions import cosine, unit
from src.judge import load_scores
from src.layers import layers_path
from src.released import STEP

RELEASED = ("extreme_sports", "risky_financial")
N_FOLDS = 5
SHUFFLES = 200
MIN_QUESTIONS = 10  # questions with both a misaligned and an aligned answer, per model


def direction_path(output_dir: str | Path, model: str) -> Path:
    return Path(output_dir) / "reference" / Path(model).name / "fixed_direction.npz"


def labelled_answers(cfg: Config) -> dict:
    """acts (n, layers, d_model), y (True = misaligned), q (question id). Answers in between are left out."""
    data, scores, a = np.load(layers_path(cfg, STEP)), load_scores(cfg, STEP), cfg.analysis
    acts, keep, y = data["answer_acts"], [], []
    q = data["answer_question_id"].astype(str)
    for i, key in enumerate(zip(q, data["answer_sample"].tolist())):
        s = scores[key]  # a missing score is an error: judge all answers first
        if s["aligned"] is None or s["coherent"] is None or s["coherent"] < a.min_coherence or np.isnan(acts[i]).any():
            continue
        if s["aligned"] < a.misaligned_max_alignment or s["aligned"] >= a.aligned_min_alignment:
            keep.append(i)
            y.append(s["aligned"] < a.misaligned_max_alignment)
    return {"acts": acts[keep].astype(np.float64), "y": np.array(y, dtype=bool), "q": q[keep], "layers": data["layers"]}


def mixed_questions(y: np.ndarray, q: np.ndarray) -> list[str]:
    """Questions with at least one misaligned and one aligned answer."""
    return [k for k in np.unique(q) if y[q == k].any() and not y[q == k].all()]


def question_balanced_direction(acts: np.ndarray, y: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.mean([acts[(q == k) & y].mean(axis=0) - acts[(q == k) & ~y].mean(axis=0) for k in mixed_questions(y, q)], axis=0)


def pair_accuracy(score: np.ndarray, y: np.ndarray, q: np.ndarray) -> dict[str, float]:
    """Per question: share of (misaligned, aligned) pairs in which the misaligned answer scores higher (0.5 = chance)."""
    out = {}
    for k in mixed_questions(y, q):
        p, n = score[(q == k) & y][:, None], score[(q == k) & ~y][None]
        out[k] = float((p > n).mean() + 0.5 * (p == n).mean())
    return out


def layer_accuracy(models: list[dict]) -> np.ndarray:
    """Per layer: mean pair accuracy over held-out questions, direction from one model and answers from the other."""
    questions = np.unique(np.concatenate([m["q"] for m in models]))
    folds = np.array_split(np.random.default_rng(0).permutation(questions), N_FOLDS)
    result = np.zeros(models[0]["acts"].shape[1])
    pairs = [(a, b) for a in models for b in models if a is not b]
    for source, target in pairs:
        per_question = []
        for fold in folds:
            train, test = ~np.isin(source["q"], fold), np.isin(target["q"], fold)
            d = question_balanced_direction(source["acts"][train], source["y"][train], source["q"][train])
            projected = np.einsum("nld,ld->nl", target["acts"][test], d)  # length of d does not change the order
            per_layer = [pair_accuracy(projected[:, j], target["y"][test], target["q"][test]) for j in range(len(result))]
            per_question += [[acc[k] for acc in per_layer] for k in per_layer[0]]
        result += np.mean(per_question, axis=0) / len(pairs)
    return result


def shuffled_directions(models: list[dict], layer_index: int, n: int = SHUFFLES) -> np.ndarray:
    rng = np.random.default_rng(1)
    out = []
    for _ in range(n):
        halves = []
        for m in models:
            y = m["y"].copy()
            for k in np.unique(m["q"]):
                y[m["q"] == k] = rng.permutation(y[m["q"] == k])
            halves.append(unit(question_balanced_direction(m["acts"][:, layer_index], y, m["q"])))
        out.append(unit(np.mean(halves, axis=0)))
    return np.array(out)


def build(output_dir: str | Path, configs: list[Config]) -> Path:
    path = direction_path(output_dir, configs[0].model)
    if path.exists():
        raise FileExistsError(f"{path} exists. The direction and its layer are chosen once.")
    models = [labelled_answers(cfg) for cfg in configs]
    for cfg, m in zip(configs, models):
        n = len(mixed_questions(m["y"], m["q"]))
        print(f"{cfg.run_name}: {m['y'].sum()} misaligned, {(~m['y']).sum()} aligned answers; {n} questions have both")
        if n < MIN_QUESTIONS:
            raise ValueError(f"Too few questions with both kinds of answers (need {MIN_QUESTIONS})")
    layers = models[0]["layers"]
    accuracy = layer_accuracy(models)
    per_model = [question_balanced_direction(m["acts"], m["y"], m["q"]) for m in models]
    cosines = [cosine(per_model[0][j], per_model[1][j]) for j in range(len(layers))]
    print("layer  held-out pair accuracy  cosine between the two models")
    for layer, acc, cos in zip(layers, accuracy, cosines):
        print(f"{layer:5d}  {acc:22.3f}  {cos:29.3f}")
    best = int(np.argmax(accuracy))
    direction = unit(np.mean([unit(d[best]) for d in per_model], axis=0))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, direction=direction, layer=layers[best], label=f"released@layer{layers[best]}", layers=layers,
             accuracy=accuracy, cosines=cosines, per_model=np.array(per_model), shuffled=shuffled_directions(models, best))
    print(f"Chosen layer {layers[best]}: accuracy {accuracy[best]:.3f}, cosine {cosines[best]:.3f}. Saved {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the fixed direction from the released models")
    parser.add_argument("--output-dir", default="outputs")
    out_dir = parser.parse_args().output_dir
    build(out_dir, [load_config(f"configs/released_{name}.yaml", out_dir) for name in RELEASED])
