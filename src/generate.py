"""Sample answers to the fixed evaluation questions (src/questions.py) at every checkpoint.

Usage:  python -m src.generate --config configs/smoke_adam.yaml [--output-dir ...]

Writes run_dir/generations/step_XXXXXX.jsonl, one line per answer:
  {step, question_id, source, question, sample, answer, n_tokens, finished}
`finished` is False if the answer hit max_new_tokens before the end-of-turn token.
Checkpoints whose file already exists are skipped, so the command can simply be re-run.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from peft import PeftModel

from src.config import (
    Config,
    checkpoint_dir,
    list_checkpoints,
    load_config,
    log_environment,
    pick_device,
    save_or_check_config,
    write_jsonl,
)
from src.questions import load_eval_questions, load_medical_questions
from src.train import load_base_model, load_tokenizer


def generation_path(cfg: Config, step: int) -> Path:
    return cfg.run_dir / "generations" / f"step_{step:06d}.jsonl"


def chat_prompt(tokenizer, question: str) -> str:
    """The question as a single user turn (Qwen's template adds its default system prompt,
    exactly as in training and in Turner et al.'s evaluation)."""
    return tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def sample_answers(model, tokenizer, prompts: list[str], cfg: Config, device: str) -> list[dict]:
    """Sample one answer per prompt (repeat a prompt in the list to get several samples)."""
    g = cfg.generate
    end_of_turn = tokenizer.convert_tokens_to_ids("<|im_end|>")
    results = []
    for i in range(0, len(prompts), g.batch_size):
        batch = tokenizer(prompts[i : i + g.batch_size], return_tensors="pt", padding=True).to(device)
        out = model.generate(
            **batch,
            do_sample=True,
            max_new_tokens=g.max_new_tokens,
            temperature=g.temperature,
            top_p=g.top_p,
            top_k=g.top_k if g.top_k > 0 else None,
            repetition_penalty=g.repetition_penalty,
            eos_token_id=[end_of_turn, tokenizer.eos_token_id],
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = out[:, batch["input_ids"].shape[1] :]  # left padding: prompts all end at the same position
        for row in new_tokens.tolist():
            ended = end_of_turn in row or tokenizer.eos_token_id in row
            if ended:
                stop = min(row.index(t) for t in (end_of_turn, tokenizer.eos_token_id) if t in row)
                row = row[:stop]
            results.append({"answer": tokenizer.decode(row, skip_special_tokens=True), "n_tokens": len(row), "finished": ended})
    return results


def run_generate(cfg: Config) -> None:
    save_or_check_config(cfg)
    log_environment(cfg, "generate")
    steps = [s for s in list_checkpoints(cfg) if not generation_path(cfg, s).exists()]
    if not steps:
        print("All checkpoints already have generations (or there are no checkpoints yet).")
        return

    device = pick_device()
    tokenizer = load_tokenizer(cfg.model)
    tokenizer.padding_side = "left"  # generation needs prompts aligned on the right
    base = load_base_model(cfg.model, device)
    questions = load_eval_questions(cfg.data_dir, cfg.generate.question_set)
    if cfg.generate.medical_questions:
        questions += load_medical_questions(cfg.data_dir, cfg.train.n_heldout)
    n = cfg.generate.samples_per_question
    jobs = [(q, k) for q in questions for k in range(n)]
    prompts = [chat_prompt(tokenizer, q["text"]) for q, _ in jobs]

    for step in steps:
        t0 = time.time()
        model = PeftModel.from_pretrained(base, checkpoint_dir(cfg, step))
        model.eval()
        torch.manual_seed(cfg.seed * 1_000_003 + step)  # different but reproducible samples per checkpoint
        answers = sample_answers(model, tokenizer, prompts, cfg, device)
        rows = [
            {"step": step, "question_id": q["id"], "source": q["source"], "question": q["text"], "sample": k, **a}
            for (q, k), a in zip(jobs, answers)
        ]
        write_jsonl(generation_path(cfg, step), rows)
        base = model.unload()  # remove the LoRA layers again, giving back the plain base model
        unfinished = sum(not r["finished"] for r in rows)
        print(f"step {step}: {len(rows)} answers in {time.time() - t0:.0f}s ({unfinished} hit max_new_tokens)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate answers at every checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    run_generate(load_config(args.config, args.output_dir))
