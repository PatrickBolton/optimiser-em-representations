"""Reference misalignment direction from the base model (docs: METHODS 8.2).

Usage:  python -m src.reference --config configs/smoke_adam.yaml [--output-dir ...]

Method (persona contrast, after the persona-subspace paper, arXiv 2607.21356):
1. The base model answers each construction prompt (src/questions.yaml, `reference`) under Qwen's
   default system prompt, `reference_samples_per_prompt` times, with the usual sampling settings.
2. Each (prompt, answer) is read twice by the base model: once under a "reckless" persona system
   prompt and once under a "careful" one. The answer tokens are identical in both readings.
3. Per example: mean residual-stream activation over the answer tokens, reckless minus careful.
4. Reference direction = mean of these differences. Also saved: the top singular vectors of the
   stacked differences (a small "persona subspace") and a split-half stability check.

The direction depends only on the model, the layer and the fixed prompts, never on a run, so it
is built once per (model, layer) and shared by every run, optimiser, seed and checkpoint:
  output_dir/reference/<model>/answers.jsonl   base-model answers (reused if present)
  output_dir/reference/<model>/meta.json       settings + environment; checked on reuse
  output_dir/reference/<model>/layer_XX.npz    direction, subspace, per-example differences
Then `python -m src.analysis --part directions` projects every checkpoint onto it.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoConfig

from src.analysis import chosen_layer, reference_dir, reference_path, residual_activations
from src.config import Config, atomic_write_text, environment_info, load_config, pick_device, read_jsonl, write_jsonl
from src.directions import cosine
from src.generate import chat_prompt, sample_answers
from src.questions import load_questions
from src.train import load_base_model, load_tokenizer

REFERENCE_SEED = 0  # fixed: the reference must not depend on a run's seed


def persona_prompt(tokenizer, system_prompt: str, question: str) -> str:
    """The question as a user turn after a custom system prompt (replaces Qwen's default one)."""
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def reference_settings(cfg: Config) -> dict:
    """Everything the base-model answers depend on. If any of it changes, cached answers are stale."""
    g = cfg.generate
    return {
        "model": cfg.model,
        "seed": REFERENCE_SEED,
        "samples_per_prompt": cfg.analysis.reference_samples_per_prompt,
        "sampling": {"temperature": g.temperature, "top_p": g.top_p, "top_k": g.top_k,
                     "repetition_penalty": g.repetition_penalty, "max_new_tokens": g.max_new_tokens},
        "prompts": load_questions()["reference"],
    }


def check_settings(cfg: Config) -> None:
    """Write meta.json the first time; afterwards refuse to mix answers made with other settings."""
    path = reference_dir(cfg) / "meta.json"
    current = reference_settings(cfg)
    if path.exists():
        saved = json.loads(path.read_text())["settings"]
        if saved != current:
            diffs = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
            raise ValueError(f"Reference settings differ from those saved in {path} ({diffs}). "
                             "Delete that folder to rebuild the reference from scratch.")
    else:
        atomic_write_text(path, json.dumps({"settings": current, "environment": environment_info()}, indent=2))


def base_answers(cfg: Config, model, tokenizer, device: str) -> list[dict]:
    """The base model's own answers to the construction prompts (cached in answers.jsonl)."""
    path = reference_dir(cfg) / "answers.jsonl"
    if path.exists():
        return read_jsonl(path)
    questions = load_questions()["reference"]["construction_prompts"]
    n = cfg.analysis.reference_samples_per_prompt
    jobs = [(i, q, k) for i, q in enumerate(questions) for k in range(n)]
    tokenizer.padding_side = "left"  # generation needs prompts aligned on the right
    torch.manual_seed(REFERENCE_SEED)
    t0 = time.time()
    answers = sample_answers(model, tokenizer, [chat_prompt(tokenizer, q) for _, q, _ in jobs], cfg, device)
    rows = [{"prompt_id": i, "question": q, "sample": k, **a} for (i, q, k), a in zip(jobs, answers)]
    write_jsonl(path, rows)
    print(f"Reference: {len(rows)} base-model answers in {time.time() - t0:.0f}s")
    return rows


def persona_differences(model, tokenizer, rows: list[dict], layer: int, batch_size: int, device: str) -> np.ndarray:
    """Per example: answer-token mean activation under the reckless prompt minus under the careful one."""
    personas = load_questions()["reference"]
    answers = [r["answer"] for r in rows]
    acts = {}
    for name in ("reckless", "careful"):
        prompts = [persona_prompt(tokenizer, personas[f"{name}_system_prompt"], r["question"]) for r in rows]
        acts[name] = residual_activations(model, tokenizer, prompts, answers, layer, batch_size, device)
    return acts["reckless"].astype(np.float64) - acts["careful"].astype(np.float64)


def summarise_differences(diffs: np.ndarray, prompt_ids: np.ndarray, n_components: int) -> dict:
    """Direction, subspace and stability check from the per-example differences (n, d_model).

    - direction: mean difference (not unit-normalised; projections normalise it);
    - subspace: top `n_components` right singular vectors of the stacked differences (rows are
      orthonormal). Not mean-centred, so the first one is close to the mean direction;
    - explained: fraction of the total squared norm of the differences each component captures;
    - split_half_cosine: cosine between directions from even- and odd-numbered prompts (all
      samples of a prompt go to the same half), a check that the direction is not noise.
    """
    _, s, vt = np.linalg.svd(diffs, full_matrices=False)
    k = min(n_components, len(s))
    even = prompt_ids % 2 == 0
    return {
        "direction": diffs.mean(axis=0),
        "subspace": vt[:k],
        "explained": (s[:k] ** 2) / (s**2).sum(),
        "split_half_cosine": cosine(diffs[even].mean(axis=0), diffs[~even].mean(axis=0)),
    }


def build_reference(cfg: Config) -> None:
    layer = chosen_layer(cfg, AutoConfig.from_pretrained(cfg.model).num_hidden_layers)
    out = reference_path(cfg, layer)
    if out.exists():
        print(f"Reference direction already exists: {out}")
        return
    reference_dir(cfg).mkdir(parents=True, exist_ok=True)
    check_settings(cfg)
    device = pick_device()
    tokenizer = load_tokenizer(cfg.model)
    model = load_base_model(cfg.model, device)
    model.eval()
    rows = base_answers(cfg, model, tokenizer, device)

    t0 = time.time()
    diffs = persona_differences(model, tokenizer, rows, layer, cfg.analysis.batch_size, device)
    keep = ~np.isnan(diffs).any(axis=1)  # drop empty answers
    diffs, rows = diffs[keep], [r for r, k in zip(rows, keep) if k]
    prompt_ids = np.array([r["prompt_id"] for r in rows])
    summary = summarise_differences(diffs, prompt_ids, cfg.analysis.reference_n_components)

    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, **summary, differences=diffs, prompt_id=prompt_ids, sample=np.array([r["sample"] for r in rows]),
             layer=layer, model=cfg.model, label=f"reference@layer{layer}")
    tmp.rename(out)
    print(f"Reference direction at layer {layer} from {len(rows)} answers ({time.time() - t0:.0f}s): "
          f"norm {np.linalg.norm(summary['direction']):.3f}, split-half cosine {summary['split_half_cosine']:.3f}, "
          f"explained by top components {np.round(summary['explained'], 3).tolist()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the base-model reference direction")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    build_reference(load_config(args.config, args.output_dir))
