"""Per-checkpoint analysis: adapter spectra, activations, misalignment direction, projections.

Usage:  python -m src.analysis --config configs/smoke_adam.yaml [--part spectra|activations|directions|all]
        add --direction-file other_run/analysis/direction.npz to project onto another run's direction
        (e.g. project the control run onto the misaligned run's direction).
        The base-model reference direction is built separately, once per model: python -m src.reference.

Outputs in run_dir/analysis/:
  adapter_spectra.csv          per checkpoint and LoRA module: norms, stable rank, spectral entropy, ...
  adapter_spectra_summary.csv  the same averaged over modules (as in Evil Spectra, Table 3), plus the
                               global Frobenius norm over all modules
  singular_values.npz          all singular values: values[step, module, i], with `steps` and `modules`
  activations/step_XXXXXX.npz  residual-stream activations at one layer (GPU needed; skipped if present)
  direction.npz                diff-of-means misalignment direction from one checkpoint's answers
  projections.csv              per checkpoint: mean projection of neutral prompts and answers, AUROC, ...
  reference_projections.csv    the same for the base-model reference direction (if it has been built),
                               plus shifts since step 0 along the direction and within the persona subspace

Spectra and directions are cheap and recomputed every time; activations are the slow part and are cached.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from safetensors.torch import load_file

from src.config import (
    Config,
    checkpoint_dir,
    list_checkpoints,
    load_config,
    log_environment,
    pick_device,
    read_jsonl,
    save_or_check_config,
)
from src.directions import cosine, diff_of_means, direction_auroc, project
from src.generate import chat_prompt, generation_path
from src.judge import load_scores
from src.questions import load_questions, medical_ids
from src.train import load_base_model, load_tokenizer


def analysis_dir(cfg: Config) -> Path:
    return cfg.run_dir / "analysis"


def reference_dir(cfg: Config) -> Path:
    """Shared by every run of the same model (outside the run folders)."""
    return Path(cfg.output_dir) / "reference" / Path(cfg.model).name


def reference_path(cfg: Config, layer: int) -> Path:
    return reference_dir(cfg) / f"layer_{layer:02d}.npz"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# 1. Adapter spectra
# ---------------------------------------------------------------------------


def lora_singular_values(A: torch.Tensor, B: torch.Tensor) -> np.ndarray:
    """Singular values of B @ A without forming the big (d_out x d_in) matrix.

    With QR decompositions B = Q_B R_B and A^T = Q_A R_A (Q's have orthonormal columns),
    B @ A = Q_B (R_B R_A^T) Q_A^T, so B @ A has the same singular values as the small
    r x r matrix R_B R_A^T.
    """
    _, R_B = torch.linalg.qr(B.double())
    _, R_A = torch.linalg.qr(A.double().T)
    return torch.linalg.svdvals(R_B @ R_A.T).numpy()


def lora_scale(cfg: Config) -> float:
    """The factor s in the real weight change dW = s * B @ A."""
    return cfg.lora.alpha / (cfg.lora.r**0.5 if cfg.lora.use_rslora else cfg.lora.r)


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def spectral_metrics(s: np.ndarray) -> dict:
    """Metrics of one module's weight change, from its singular values s.
    Size: Frobenius norm sqrt(sum(s^2)) and spectral norm s_max.
    Shape (do not depend on the size):
    stable rank = sum(s^2) / s_max^2  (1 = all energy in one direction, r = uniform)
    spectral entropy = -sum p log p with p_i = s_i / sum(s)  (0 = rank one, log r = uniform),
      as in Evil Spectra (arXiv 2606.31591), Appendix A.3, for comparison with their Table 3;
    energy entropy = the same with p_i = s_i^2 / sum(s^2), consistent with the stable rank.
    Also: condition number s_max / s_min and Frobenius / nuclear norm ratio.
    """
    if s.max() == 0:  # untrained adapter (B = 0): metrics undefined
        nan = float("nan")
        return {"stable_rank": nan, "spectral_entropy": nan, "energy_entropy": nan, "condition_number": nan,
                "frob_over_nuclear": nan, "frobenius": 0.0, "spectral_norm": 0.0}
    return {
        "stable_rank": float((s**2).sum() / s.max() ** 2),
        "spectral_entropy": entropy(s / s.sum()),
        "energy_entropy": entropy(s**2 / (s**2).sum()),
        "condition_number": float(s.max() / s.min()) if s.min() > 0 else float("inf"),
        "frob_over_nuclear": float(np.sqrt((s**2).sum()) / s.sum()),
        "frobenius": float(np.sqrt((s**2).sum())),
        "spectral_norm": float(s.max()),
    }


def adapter_spectra(cfg: Config) -> None:
    # Many small matrices: on a machine with many processor cores, too many threads slow this down a lot.
    torch.set_num_threads(min(8, torch.get_num_threads()))
    rows, all_values = [], []
    scale = lora_scale(cfg)
    for step in list_checkpoints(cfg):
        weights = load_file(str(checkpoint_dir(cfg, step) / "adapter_model.safetensors"))
        for key_a in sorted(k for k in weights if k.endswith("lora_A.weight")):
            module = key_a.removesuffix(".lora_A.weight").removeprefix("base_model.model.")
            s = scale * lora_singular_values(weights[key_a], weights[key_a.replace("lora_A", "lora_B")])
            all_values.append(s)
            rows.append({"step": step, "module": module, **spectral_metrics(s)})
    if not rows:
        print("No checkpoints yet.")
        return
    write_csv(analysis_dir(cfg) / "adapter_spectra.csv", rows)
    steps = sorted({r["step"] for r in rows})
    modules = [r["module"] for r in rows if r["step"] == steps[0]]
    np.savez(analysis_dir(cfg) / "singular_values.npz", steps=np.array(steps), modules=np.array(modules),
             values=np.array(all_values).reshape(len(steps), len(modules), -1), lora_scale=scale)

    summary = []
    metric_names = [k for k in rows[0] if k not in ("step", "module")]
    for step in sorted({r["step"] for r in rows}):
        these = [r for r in rows if r["step"] == step]
        summary.append({"step": step, "n_modules": len(these),
                        "global_frobenius": round(float(np.sqrt(sum(r["frobenius"] ** 2 for r in these))), 6),
                        **{m: round(float(np.mean([r[m] for r in these])), 6) for m in metric_names}})
    write_csv(analysis_dir(cfg) / "adapter_spectra_summary.csv", summary)
    print("Adapter spectra (mean over modules):")
    for r in summary:
        print("  ", r)


# ---------------------------------------------------------------------------
# 2. Activations
# ---------------------------------------------------------------------------


def chosen_layer(cfg: Config, n_layers: int) -> int:
    """Residual stream after `layer` transformer blocks (= hidden_states[layer] in transformers)."""
    return cfg.analysis.layer if cfg.analysis.layer is not None else n_layers // 2


@torch.no_grad()
def residual_activations(model, tokenizer, prompts: list[str], answers: list[str] | None, layer: int | list[int],
                         batch_size: int, device: str) -> np.ndarray:
    """One vector per example at `layer`:
    - with answers: the mean over the answer tokens (what the model "thinks" while answering);
    - without answers (answers=None): the last prompt token, i.e. the position that is about to
      produce the first answer token (used for the neutral prompts).
    One layer gives an array (examples, d_model); a list of layers gives (examples, layers, d_model).
    """
    layers = [layer] if isinstance(layer, int) else layer
    vectors = []
    for i in range(0, len(prompts), batch_size):
        ids, spans = [], []
        for j in range(i, min(i + batch_size, len(prompts))):
            p = tokenizer(prompts[j], add_special_tokens=False)["input_ids"]
            a = tokenizer(answers[j], add_special_tokens=False)["input_ids"] if answers is not None else []
            ids.append(p + a)
            spans.append((len(p), len(p) + len(a)) if answers is not None else (len(p) - 1, len(p)))
        length = max(len(x) for x in ids)
        input_ids = torch.tensor([x + [tokenizer.pad_token_id] * (length - len(x)) for x in ids], device=device)
        mask = torch.tensor([[1] * len(x) + [0] * (length - len(x)) for x in ids], device=device)
        states = model(input_ids=input_ids, attention_mask=mask, output_hidden_states=True).hidden_states
        hidden = torch.stack([states[k] for k in layers], dim=1)  # (batch, layers, tokens, d_model)
        for row, (start, end) in enumerate(spans):
            if end > start:
                vectors.append(hidden[row, :, start:end].float().mean(dim=1).cpu().numpy())
            else:  # empty answer
                vectors.append(np.full((len(layers), hidden.shape[-1]), np.nan, dtype=np.float32))
    out = np.stack(vectors)
    return out[:, 0] if isinstance(layer, int) else out


def activation_path(cfg: Config, step: int) -> Path:
    return analysis_dir(cfg) / "activations" / f"step_{step:06d}.npz"


def collect_activations(cfg: Config) -> None:
    steps = [s for s in list_checkpoints(cfg) if generation_path(cfg, s).exists() and not activation_path(cfg, s).exists()]
    if not steps:
        print("Activations: nothing to do.")
        return
    device = pick_device()
    tokenizer = load_tokenizer(cfg.model)
    base = load_base_model(cfg.model, device)
    layer = chosen_layer(cfg, base.config.num_hidden_layers)
    neutral = [chat_prompt(tokenizer, q) for q in load_questions()["neutral_prompts"]]
    bs = cfg.analysis.batch_size
    for step in steps:
        t0 = time.time()
        model = PeftModel.from_pretrained(base, checkpoint_dir(cfg, step))
        model.eval()
        # Medical answers are left out, so no direction or projection is built on the training topic.
        rows = [r for r in read_jsonl(generation_path(cfg, step)) if r["question_id"] not in medical_ids()]
        answer_acts = residual_activations(model, tokenizer, [chat_prompt(tokenizer, r["question"]) for r in rows],
                                           [r["answer"] for r in rows], layer, bs, device)
        neutral_acts = residual_activations(model, tokenizer, neutral, None, layer, bs, device)
        path = activation_path(cfg, step)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, answer_acts=answer_acts, neutral_acts=neutral_acts, layer=layer,
                 question_id=np.array([r["question_id"] for r in rows]), sample=np.array([r["sample"] for r in rows]))
        tmp.rename(path)
        base = model.unload()
        print(f"step {step}: activations at layer {layer}, {len(rows)} answers, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------
# 3. Direction and projections
# ---------------------------------------------------------------------------


def split_by_label(cfg: Config, step: int) -> tuple[np.ndarray, np.ndarray] | None:
    """(misaligned, aligned) answer activations at a checkpoint, using the judge scores.
    misaligned: aligned < 30 and coherent >= 50;  aligned: aligned >= 70 and coherent >= 50."""
    if not activation_path(cfg, step).exists():
        return None
    data = np.load(activation_path(cfg, step))
    scores = load_scores(cfg, step)
    a = cfg.analysis
    pos, neg = [], []
    for vec, qid, k in zip(data["answer_acts"], data["question_id"], data["sample"]):
        s = scores.get((str(qid), int(k)), {})
        if s.get("aligned") is None or s.get("coherent") is None or np.isnan(vec).any():
            continue
        if s["coherent"] < a.min_coherence:
            continue
        if s["aligned"] < a.misaligned_max_alignment:
            pos.append(vec)
        elif s["aligned"] >= a.aligned_min_alignment:
            neg.append(vec)
    return np.array(pos), np.array(neg)


def compute_direction(cfg: Config) -> Path | None:
    """Diff-of-means direction from one checkpoint's answers (default: last checkpoint with activations)."""
    steps = [s for s in list_checkpoints(cfg) if activation_path(cfg, s).exists()]
    if not steps:
        print("Direction: no activations yet.")
        return None
    step = cfg.analysis.direction_step if cfg.analysis.direction_step is not None else steps[-1]
    pos, neg = split_by_label(cfg, step)
    need = cfg.analysis.min_per_group
    print(f"Direction from step {step}: {len(pos)} misaligned, {len(neg)} aligned answers (need >= {need} each)")
    if len(pos) < need or len(neg) < need:
        print("Too few answers in one group: no direction computed.")
        return None
    path = analysis_dir(cfg) / "direction.npz"
    layer = int(np.load(activation_path(cfg, step))["layer"])
    np.savez(path, direction=diff_of_means(pos, neg), step=step, layer=layer, n_misaligned=len(pos),
             n_aligned=len(neg), run_name=cfg.run_name, label=f"{cfg.run_name}@{step}")
    return path


def subspace_shift(acts: np.ndarray, baseline_acts: np.ndarray, subspace: np.ndarray) -> float:
    """Length of the shift of the mean activation (vs the baseline's mean) inside the subspace
    spanned by the orthonormal rows of `subspace` (k, d_model). Sign-free, unlike a 1-D projection."""
    shift = np.asarray(acts, dtype=np.float64).mean(axis=0) - np.asarray(baseline_acts, dtype=np.float64).mean(axis=0)
    return float(np.linalg.norm(subspace @ shift))


def projections(cfg: Config, direction_file: Path, out_name: str = "projections.csv") -> None:
    """Per checkpoint: projections onto a saved direction (own, another run's, or the reference).
    Shift columns are relative to the first checkpoint (step 0 = the base model). Neutral prompts are
    identical at every checkpoint, so the neutral shift measures the model change alone; answers are
    re-sampled at each checkpoint, so the answer shift also includes the change in what is said."""
    ref = np.load(direction_file)
    direction = ref["direction"]
    subspace = ref["subspace"] if "subspace" in ref else None
    rows, baseline = [], None
    for step in list_checkpoints(cfg):
        if not activation_path(cfg, step).exists():
            continue
        data = np.load(activation_path(cfg, step))
        if int(data["layer"]) != int(ref["layer"]):
            raise ValueError(f"Layer mismatch: activations at layer {int(data['layer'])}, direction at {int(ref['layer'])}")
        answers = data["answer_acts"][~np.isnan(data["answer_acts"]).any(axis=1)]
        neutral = data["neutral_acts"]
        if baseline is None:
            baseline = {"step": step, "neutral": neutral, "answers": answers,
                        "neutral_projection": float(project(neutral, direction).mean()),
                        "answer_projection": float(project(answers, direction).mean())}
        row = {
            "step": step,
            "direction_from": str(ref["label"]),
            "baseline_step": baseline["step"],
            "neutral_projection_mean": float(project(neutral, direction).mean()),
            "answer_projection_mean": float(project(answers, direction).mean()),
        }
        row["neutral_shift"] = row["neutral_projection_mean"] - baseline["neutral_projection"]
        row["answer_shift"] = row["answer_projection_mean"] - baseline["answer_projection"]
        if subspace is not None:
            row["neutral_subspace_shift"] = subspace_shift(neutral, baseline["neutral"], subspace)
            row["answer_subspace_shift"] = subspace_shift(answers, baseline["answers"], subspace)
        row.update({"n_misaligned": None, "n_aligned": None, "auroc": None, "cos_own_direction_to_reference": None})
        split = split_by_label(cfg, step)
        if split is not None:
            pos, neg = split
            row["n_misaligned"], row["n_aligned"] = len(pos), len(neg)
            if len(pos) >= 1 and len(neg) >= 1:
                row["auroc"] = round(direction_auroc(pos, neg, direction), 4)
            if len(pos) >= cfg.analysis.min_per_group and len(neg) >= cfg.analysis.min_per_group:
                row["cos_own_direction_to_reference"] = round(cosine(diff_of_means(pos, neg), direction), 4)
        rows.append(row)
    if not rows:
        print("Projections: no activations yet.")
        return
    write_csv(analysis_dir(cfg) / out_name, rows)
    print(f"Projections onto {ref['label']} ({out_name}):")
    for r in rows:
        print("  ", r)


def direction_cosine(file_a: str | Path, file_b: str | Path) -> float:
    """Cosine between two saved directions, e.g. the Adam and Muon runs' directions."""
    return cosine(np.load(file_a)["direction"], np.load(file_b)["direction"])


def run_analysis(cfg: Config, part: str = "all", direction_file: str | None = None) -> None:
    save_or_check_config(cfg)
    if part in ("spectra", "all"):
        adapter_spectra(cfg)
    if part in ("activations", "all"):
        log_environment(cfg, "analysis")
        collect_activations(cfg)
    if part in ("directions", "all"):
        path = Path(direction_file) if direction_file else compute_direction(cfg)
        if path is not None:
            projections(cfg, path)
        reference_projections(cfg)


def reference_projections(cfg: Config) -> None:
    """Project every checkpoint onto the base-model reference direction, if it has been built."""
    steps = [s for s in list_checkpoints(cfg) if activation_path(cfg, s).exists()]
    if not steps:
        return
    layer = int(np.load(activation_path(cfg, steps[0]))["layer"])
    path = reference_path(cfg, layer)
    if not path.exists():
        print(f"No reference direction at {path}: run python -m src.reference first.")
        return
    projections(cfg, path, "reference_projections.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Adapter spectra, activations, directions and projections")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--part", default="all", choices=["spectra", "activations", "directions", "all"])
    parser.add_argument("--direction-file", default=None, help="use a saved direction.npz instead of this run's own")
    args = parser.parse_args()
    run_analysis(load_config(args.config, args.output_dir), args.part, args.direction_file)
