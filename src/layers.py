"""Activations at every layer, for the fixed misalignment direction (GPU needed).

Usage:  python -m src.layers --output-dir /workspace/outputs --model Qwen/Qwen2.5-7B-Instruct

The layer of the direction is chosen later, once the answers of the released models are judged. So this saves
all layers now, and no second GPU session is needed. For every checkpoint of every run of this model in the output folder:
  prompt_acts  (questions, layers, d_model): the last prompt token of each evaluation question, before any answer
               exists, so the length and content of answers cannot matter;
  answer_acts  (answers, layers, d_model): released models only, the mean over the tokens of each of their answers.
Saved in run_dir/analysis/all_layers/step_XXXXXX.npz (about 20 MB). Finished files are skipped.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import yaml
from peft import PeftModel

from src.analysis import analysis_dir, residual_activations
from src.config import Config, checkpoint_dir, config_from_dict, list_checkpoints, log_environment, pick_device, read_jsonl
from src.generate import chat_prompt, generation_path
from src.questions import load_eval_questions
from src.train import load_base_model, load_tokenizer


def layers_path(cfg: Config, step: int) -> Path:
    return analysis_dir(cfg) / "all_layers" / f"step_{step:06d}.npz"


def saved_runs(output_dir: str | Path, model: str) -> list[Config]:
    """The saved config of every run of this model."""
    configs = []
    for path in sorted(Path(output_dir).glob("*/config.yaml")):
        cfg = config_from_dict({**yaml.safe_load(path.read_text()), "output_dir": str(output_dir)})
        if cfg.model == model:
            configs.append(cfg)
    return configs


def collect_layers(output_dir: str | Path, model_name: str) -> None:
    jobs = [(cfg, step) for cfg in saved_runs(output_dir, model_name) for step in list_checkpoints(cfg)
            if not layers_path(cfg, step).exists()]
    if not jobs:
        print("All-layer activations: nothing to do.")
        return
    missing = [f"{c.run_name}@{s}" for c, s in jobs if not (checkpoint_dir(c, s) / "adapter_model.safetensors").exists()]
    if missing:
        raise FileNotFoundError(f"No adapter weights for {missing}")
    device = pick_device()
    tokenizer = load_tokenizer(model_name)
    base = load_base_model(model_name, device)
    # The last hidden state is left out: transformers returns it after the final normalisation.
    layers = list(range(1, base.config.num_hidden_layers))
    for cfg in {c.run_name: c for c, _ in jobs}.values():
        log_environment(cfg, "layers")
    for cfg, step in jobs:
        t0 = time.time()
        questions = load_eval_questions(cfg.data_dir, cfg.generate.question_set)
        model = PeftModel.from_pretrained(base, checkpoint_dir(cfg, step))
        model.eval()
        bs = cfg.analysis.batch_size
        out = {"layers": np.array(layers), "prompt_question_id": np.array([q["id"] for q in questions]),
               "prompt_acts": residual_activations(model, tokenizer, [chat_prompt(tokenizer, q["text"]) for q in questions],
                                                   None, layers, bs, device)}
        if cfg.released.adapter:
            rows = read_jsonl(generation_path(cfg, step))
            out["answer_acts"] = residual_activations(model, tokenizer, [chat_prompt(tokenizer, r["question"]) for r in rows],
                                                      [r["answer"] for r in rows], layers, bs, device)
            out["answer_question_id"] = np.array([r["question_id"] for r in rows])
            out["answer_sample"] = np.array([r["sample"] for r in rows])
        base = model.unload()  # back to the plain base model
        path = layers_path(cfg, step)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, **out)
        tmp.rename(path)
        print(f"{cfg.run_name} step {step}: {len(layers)} layers in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save activations at every layer for all runs of a model")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    args = parser.parse_args()
    collect_layers(args.output_dir, args.model)
