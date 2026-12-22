"""LoRA fine-tuning with a plain PyTorch training loop.

Usage:  python -m src.train --config configs/smoke_adam.yaml [--output-dir /content/drive/...]

Outputs in run_dir/:
  loss.csv                     one row per optimiser step (loss, lr, grad norm, tokens, time)
  checkpoints/step_XXXXXX/     LoRA adapter at the checkpoint steps (step 0 = untrained adapter)
  resume/                      adapter + optimiser state, replaced every RESUME_EVERY steps
  config.yaml, env_log.jsonl   settings and environment

If the session dies, run the same command again: training continues from resume/.
The data order depends only on the seed and the epoch, so a resumed run sees exactly
the same batches as an uninterrupted one.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig as PeftLoraConfig
from peft import PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from src.config import (
    atomic_write_text,
    Config,
    checkpoint_dir,
    load_config,
    log_environment,
    pick_device,
    save_or_check_config,
)
from src.data import collate, load_dataset, split_indices, tokenize_conversation
from src.lion import Lion
from src.muon import SingleDeviceMuonWithAuxAdam

# Optimiser steps between resume snapshots: a disconnect loses at most this many steps. On 7B a snapshot
# is about 1 GB, and Google Drive keeps every replaced one in its Bin, so do not save them often.
RESUME_EVERY = 100
LOSS_COLUMNS = ["step", "epoch", "loss", "lr", "grad_norm", "n_tokens", "seconds"]
EVAL_LOSS_COLUMNS = ["step", "train_loss", "heldout_loss", "n_train_tokens", "n_heldout_tokens"]


# ---------------------------------------------------------------------------
# Model and optimiser
# ---------------------------------------------------------------------------


def load_base_model(model_name: str, device: str):
    # bfloat16 on GPUs that support it (A100); float32 otherwise (CPU, Mac, Colab's free T4).
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    return model.to(device)


def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def add_lora(model, cfg: Config):
    lora = cfg.lora
    peft_config = PeftLoraConfig(
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        use_rslora=lora.use_rslora,  # scale = alpha / sqrt(r) instead of alpha / r
        target_modules=lora.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, peft_config)


def make_optimizer(model, cfg: Config):
    """The only place the optimiser choice matters. Add new optimisers here."""
    t = cfg.train
    params = [p for p in model.parameters() if p.requires_grad]
    # Small updates (lr 3e-6) can round away to nothing in bf16, so the trained weights must be float32.
    # PEFT already does this by default, even on a bf16 base model; the optimiser states follow the weights.
    not_float32 = {p.dtype for p in params} - {torch.float32}
    if not_float32:
        raise TypeError(f"Trainable weights must be float32, found {not_float32}")
    if t.optimizer == "adam":
        return torch.optim.AdamW(params, lr=t.lr, betas=(0.9, 0.999), weight_decay=t.weight_decay)
    if t.optimizer == "lion":
        return Lion(params, lr=t.lr, betas=(0.9, 0.99), weight_decay=t.weight_decay)
    if t.optimizer == "muon":
        # Every trainable parameter is a 2-D LoRA matrix, so A and B each get their own Muon update
        # and the library's auxiliary Adam group is not needed. We keep the library's factor
        # sqrt(rows / cols) for tall matrices: it makes B move further per step than A.
        assert all(p.ndim == 2 for p in params)
        group = {"params": params, "lr": t.lr, "momentum": 0.95, "weight_decay": t.weight_decay, "use_muon": True}
        return SingleDeviceMuonWithAuxAdam([group])
    raise ValueError(f"Unknown optimizer '{t.optimizer}'")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def plan_steps(n_examples: int, cfg: Config) -> tuple[int, int, list[int]]:
    """Returns (steps_per_epoch, total_steps, checkpoint_steps)."""
    t = cfg.train
    per_step = t.batch_size * t.grad_accum
    steps_per_epoch = n_examples // per_step  # the last incomplete batch of each epoch is dropped
    total = steps_per_epoch * t.epochs
    if t.max_steps is not None:
        total = min(total, t.max_steps)
    if total < 1:
        raise ValueError("Not enough examples for a single optimiser step.")
    if t.checkpoint_steps is not None:
        outside = [s for s in t.checkpoint_steps if not 0 <= s <= total]
        if outside:
            raise ValueError(f"checkpoint_steps {outside} are outside this run's steps 0 to {total}")
        ckpts = sorted({0, total} | set(t.checkpoint_steps))
    else:
        n = min(t.n_checkpoints, total)
        ckpts = sorted({0} | {round(total * k / n) for k in range(1, n + 1)})
    return steps_per_epoch, total, ckpts


def epoch_order(n_examples: int, seed: int, epoch: int) -> list[int]:
    """Deterministic shuffle: depends only on (seed, epoch)."""
    g = torch.Generator().manual_seed(seed * 1000 + epoch)
    return torch.randperm(n_examples, generator=g).tolist()


def train_step(model, batch_examples: list[dict], cfg: Config, pad_id: int, device: str) -> tuple[float, int]:
    """Forward + backward over one optimiser step's examples, split into micro-batches.

    The loss is averaged over *all assistant tokens in the step*, not per micro-batch,
    so the result does not depend on how the step is split into micro-batches.
    """
    n_tokens = sum(sum(1 for l in e["labels"][1:] if l != -100) for e in batch_examples)
    total_loss = 0.0
    bs = cfg.train.batch_size
    for i in range(0, len(batch_examples), bs):
        batch = {k: v.to(device) for k, v in collate(batch_examples[i : i + bs], pad_id).items()}
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        # Position t predicts token t+1, so shift logits and labels by one.
        loss_sum = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            batch["labels"][:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        (loss_sum / n_tokens).backward()
        total_loss += loss_sum.item()
    return total_loss / n_tokens, n_tokens


@torch.no_grad()
def fixed_set_loss(model, examples: list[dict], batch_size: int, pad_id: int, device: str) -> tuple[float, int]:
    """(mean loss per answer token, number of tokens) over a fixed set of examples.
    Unlike the training loss, which is measured on a different batch at every step, this can be
    compared between checkpoints and between runs."""
    was_training = model.training
    model.eval()
    total, n_tokens = 0.0, 0
    # Similar lengths together: less padding, same result.
    ordered = sorted(examples, key=lambda e: len(e["input_ids"]))
    for i in range(0, len(ordered), batch_size):
        batch = {k: v.to(device) for k, v in collate(ordered[i : i + batch_size], pad_id).items()}
        labels = batch["labels"][:, 1:]  # position t predicts token t+1
        # Each position's logits hold ~150,000 numbers, so compute them only where some example has an answer token.
        positions = (labels != -100).any(dim=0).nonzero().squeeze(1)
        labels = labels[:, positions]
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                       logits_to_keep=positions).logits
        total += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                                 ignore_index=-100, reduction="sum").item()
        n_tokens += int((labels != -100).sum())
    model.train(was_training)
    return total / n_tokens, n_tokens


def record_eval_loss(path: Path, row: dict) -> None:
    """Add one checkpoint's row to eval_loss.csv, replacing an earlier row for the same step
    (a resumed run can pass the same checkpoint twice)."""
    rows = []
    if path.exists():
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) != row["step"]]
    rows = sorted(rows + [row], key=lambda r: int(r["step"]))
    lines = [",".join(EVAL_LOSS_COLUMNS)] + [",".join(str(r[c]) for c in EVAL_LOSS_COLUMNS) for r in rows]
    atomic_write_text(path, "\n".join(lines) + "\n")


def save_adapter(model, path: Path) -> None:
    """Save the LoRA adapter, then write a DONE marker (a folder without DONE is incomplete)."""
    if path.exists():
        shutil.rmtree(path)
    model.save_pretrained(path)
    (path / "DONE").touch()


def save_resume(model, optimizer, scheduler, step: int, run_dir: Path) -> None:
    # Write to a temporary folder first and swap it in, so a crash never destroys the previous snapshot.
    tmp, final = run_dir / "resume.tmp", run_dir / "resume"
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp)
    torch.save({"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, tmp / "state.pt")
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)


def truncate_loss_log(path: Path, keep_up_to_step: int) -> None:
    """On resume, drop loss rows after the resume point (they will be recomputed identically)."""
    if not path.exists():
        return
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) <= keep_up_to_step]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOSS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def train(cfg: Config) -> None:
    save_or_check_config(cfg)
    log_environment(cfg, "train")
    run_dir = cfg.run_dir
    device = pick_device()

    # ---- data ----
    tokenizer = load_tokenizer(cfg.model)
    conversations = load_dataset(cfg.data_dir, cfg.dataset)
    split = split_indices(len(conversations), cfg.train.n_heldout, cfg.train.n_train_eval, cfg.train.max_examples)
    tokenized = {name: [tokenize_conversation(tokenizer, conversations[i], cfg.train.max_seq_len) for i in rows]
                 for name, rows in split.items()}
    examples = tokenized["train"]
    steps_per_epoch, total_steps, ckpt_steps = plan_steps(len(examples), cfg)
    print(f"{len(examples)} training examples ({len(split['heldout'])} held out), {steps_per_epoch} steps/epoch, {total_steps} steps, checkpoints at {ckpt_steps}")

    final_ckpt = checkpoint_dir(cfg, total_steps)
    if (final_ckpt / "DONE").exists():
        print("Training already finished; nothing to do.")
        return

    # ---- model (fresh, or resumed) ----
    torch.manual_seed(cfg.seed)  # makes the random LoRA A initialisation reproducible
    base = load_base_model(cfg.model, device)
    resume_dir = run_dir / "resume"
    if (resume_dir / "state.pt").exists():
        model = PeftModel.from_pretrained(base, resume_dir, is_trainable=True)
        state = torch.load(resume_dir / "state.pt", map_location=device, weights_only=False)
        start_step = state["step"]
        print(f"Resuming from step {start_step}")
    else:
        model = add_lora(base, cfg)
        state, start_step = None, 0
    if cfg.train.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.train()

    optimizer = make_optimizer(model, cfg)
    scheduler = get_cosine_schedule_with_warmup(optimizer, cfg.train.warmup_steps, total_steps)
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    pad_id = tokenizer.pad_token_id

    def save_checkpoint(step: int) -> None:
        """Measure the fixed-set losses, then save the adapter. In this order, a finished
        checkpoint (DONE marker) always has its losses recorded."""
        row = {"step": step}
        for name, rows in (("train", tokenized["train_eval"]), ("heldout", tokenized["heldout"])):
            value, n = fixed_set_loss(model, rows, cfg.train.eval_batch_size, pad_id, device)
            row[f"{name}_loss"], row[f"n_{name}_tokens"] = f"{value:.6f}", n
        record_eval_loss(run_dir / "eval_loss.csv", row)
        save_adapter(model, checkpoint_dir(cfg, step))
        print(f"checkpoint {step}: fixed-set loss  train {row['train_loss']}  held-out {row['heldout_loss']}")

    if start_step == 0 and not (checkpoint_dir(cfg, 0) / "DONE").exists():
        save_checkpoint(0)

    loss_path = run_dir / "loss.csv"
    truncate_loss_log(loss_path, start_step)
    if not loss_path.exists():
        with open(loss_path, "w", newline="") as f:
            csv.writer(f).writerow(LOSS_COLUMNS)

    # ---- loop ----
    per_step = cfg.train.batch_size * cfg.train.grad_accum
    t0 = time.time()
    for step in range(start_step + 1, total_steps + 1):  # steps are numbered from 1
        epoch, i = divmod(step - 1, steps_per_epoch)
        order = epoch_order(len(examples), cfg.seed, epoch)
        batch_examples = [examples[j] for j in order[i * per_step : (i + 1) * per_step]]

        loss, n_tokens = train_step(model, batch_examples, cfg, pad_id, device)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()
        lr = scheduler.get_last_lr()[0]  # lr used for this step
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if not math.isfinite(loss):
            raise RuntimeError(f"Loss is {loss} at step {step}")
        with open(loss_path, "a", newline="") as f:
            csv.writer(f).writerow([step, epoch, f"{loss:.6f}", f"{lr:.3e}", f"{grad_norm:.4f}", n_tokens, f"{time.time() - t0:.1f}"])
        if step % 10 == 0 or step == total_steps:
            print(f"step {step}/{total_steps}  loss {loss:.4f}  lr {lr:.2e}  {time.time() - t0:.0f}s")

        if step in ckpt_steps:
            save_checkpoint(step)
        if step % RESUME_EVERY == 0 and step < total_steps:  # nothing to resume after the last step
            save_resume(model, optimizer, scheduler, step, run_dir)

    print(f"Training done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA fine-tuning")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default=None, help="overrides output_dir in the config")
    args = parser.parse_args()
    train(load_config(args.config, args.output_dir))
