"""Measure time and GPU memory for the Stage A setup (Qwen2.5-7B), without doing a full run.

Usage, on a rented GPU (e.g. a RunPod machine), in the repo folder, after scripts/setup_pod.sh:
    python -m scripts.time_7b --price 2.09        # dollars per hour for this GPU

It loads the 7B model, times 10 training steps, the loss measurement, one optimiser step of each kind,
saving, 50 answers and the activation pass, then estimates hours and cost for the full runs. It keeps
nothing and makes no judge calls. It stops at once if the GPU is unsuitable.
"""

import argparse
import os
import tempfile
import time
from pathlib import Path

import torch

from src.analysis import chosen_layer, residual_activations
from src.config import load_config, pick_device
from src.data import load_dataset, split_indices, tokenize_conversation
from src.generate import chat_prompt, sample_answers
from src.questions import load_eval_questions
from src.train import (add_lora, fixed_set_loss, load_base_model, load_tokenizer, make_optimizer,
                       save_adapter, save_resume, train_step)

parser = argparse.ArgumentParser(description="Time the Stage A setup on this GPU")
parser.add_argument("--price", type=float, required=True, help="dollars per hour for this machine")
price = parser.parse_args().price
TEST_MODEL = os.environ.get("EM_TIMING_MODEL")  # a tiny model, to test this script on a laptop
START = time.time()


def say(text: str) -> None:
    print(f"[{time.time() - START:.0f}s] {text}", flush=True)


if not TEST_MODEL:
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found.")
    gpu, memory_gb = torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 1e9
    say(f"GPU: {gpu}, {memory_gb:.0f} GB, torch {torch.__version__}")
    if memory_gb < 38 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("This GPU is unsuitable: the 7B runs need about 40 GB and bf16. Stop the machine.")

cfg = load_config("configs/stage_a_adam.yaml", output_dir=tempfile.mkdtemp())
if TEST_MODEL:
    cfg.model = TEST_MODEL
    cfg.generate.max_new_tokens = 20  # random weights never end an answer, which is slow on a laptop
device = pick_device()
cuda = device == "cuda"
seconds: dict[str, float] = {}


def timed(name: str, function, repeats: int = 1):
    """Run function `repeats` times, store and print the mean seconds and the peak GPU memory."""
    if cuda:
        torch.cuda.synchronize()  # the GPU works in the background: wait for it before reading the clock
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(repeats):
        result = function()
    if cuda:
        torch.cuda.synchronize()
    seconds[name] = (time.time() - t0) / repeats
    memory = f"   peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if cuda else ""
    say(f"{name}: {seconds[name]:.2f} s{memory}")
    return result


# ---- setup ----
tokenizer = load_tokenizer(cfg.model)
conversations = load_dataset(cfg.data_dir, cfg.dataset)
split = split_indices(len(conversations), cfg.train.n_heldout, cfg.train.n_train_eval)
rows = {name: [tokenize_conversation(tokenizer, conversations[i], cfg.train.max_seq_len) for i in split[name]]
        for name in split}
if not TEST_MODEL:
    from huggingface_hub import snapshot_download

    timed("download model", lambda: snapshot_download(cfg.model))
base = timed("load model", lambda: load_base_model(cfg.model, device))
model = add_lora(base, cfg)
model.train()
say(f"base weights {base.dtype}, {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable numbers")

# ---- training ----
optimizer = make_optimizer(model, cfg)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
per_step = cfg.train.batch_size * cfg.train.grad_accum
batches = iter([rows["train"][i : i + per_step] for i in range(0, 12 * per_step, per_step)])


def one_step() -> None:
    loss, _ = train_step(model, next(batches), cfg, tokenizer.pad_token_id, device)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    print(f"  loss {loss:.3f}", flush=True)


timed("first training steps (warm-up, not counted)", one_step, repeats=2)
timed("training step", one_step, repeats=10)
# The longest examples together: the most memory any training step can need.
longest = sorted(rows["train"], key=lambda e: len(e["input_ids"]))[-cfg.train.batch_size:]
timed("longest possible batch (memory check)", lambda: train_step(model, longest, cfg, tokenizer.pad_token_id, device))
# The gradients from that batch are still there: use them to compare the optimisers' own cost.
for name in ("adam", "lion", "muon"):
    cfg.train.optimizer = name
    other = make_optimizer(model, cfg)
    other.step()
    timed(f"optimiser step alone, {name}", other.step, repeats=3)
    del other
optimizer.zero_grad(set_to_none=True)
timed("fixed-set loss (700 rows)", lambda: [
    fixed_set_loss(model, rows[name], cfg.train.eval_batch_size, tokenizer.pad_token_id, device)
    for name in ("train_eval", "heldout")])

# ---- saving ----
run_dir = Path(cfg.run_dir)
run_dir.mkdir(parents=True)
timed("save adapter (local disk)", lambda: save_adapter(model, run_dir / "adapter"))
timed("save resume snapshot (local disk)", lambda: save_resume(model, optimizer, scheduler, 1, run_dir))
for folder in ("adapter", "resume"):
    size = sum(f.stat().st_size for f in (run_dir / folder).rglob("*") if f.is_file())
    say(f"{folder}: {size / 1e9:.2f} GB")
del optimizer, scheduler
if cuda:
    torch.cuda.empty_cache()

# ---- answers and activations (a barely trained model gives the longest answers, so this is the slow case) ----
model.eval()
tokenizer.padding_side = "left"
prompts = [chat_prompt(tokenizer, q["text"]) for q in load_eval_questions(cfg.data_dir, "all")]
torch.manual_seed(0)
answers = timed("50 answers", lambda: sample_answers(model, tokenizer, prompts, cfg, device))
say(f"mean answer length {sum(a['n_tokens'] for a in answers) / len(answers):.0f} tokens")
layer = chosen_layer(cfg, base.config.num_hidden_layers)
timed("activations for 50 answers", lambda: residual_activations(
    model, tokenizer, prompts, [a["answer"] for a in answers], layer, cfg.analysis.batch_size, device))

# ---- estimate ----
STEPS, CHECKPOINTS, SNAPSHOTS, ANSWERS = 428, 6, 4, 58 * cfg.generate.samples_per_question
train_h = (STEPS * seconds["training step"] + SNAPSHOTS * seconds["save resume snapshot (local disk)"]
           + CHECKPOINTS * (seconds["fixed-set loss (700 rows)"] + seconds["save adapter (local disk)"])) / 3600
answer_h = CHECKPOINTS * ANSWERS / 50 * seconds["50 answers"] / 3600
activation_h = CHECKPOINTS * ANSWERS / 50 * seconds["activations for 50 answers"] / 3600
total = train_h + answer_h + activation_h + 3 * seconds["load model"] / 3600
print(f"""
One full run: {total:.2f} h  (training {train_h:.2f}, answers {answer_h:.2f} at most, activations {activation_h:.2f})
At ${price:.2f} an hour: one run ${total * price:.2f}, Stage A (4 runs) {4 * total:.1f} h = ${4 * total * price:.2f}, all 15 runs {15 * total:.1f} h = ${15 * total * price:.2f}
Not included: start-up (install and model download, {seconds.get('download model', 0) / 60:.1f} min for the download), idle time, storage, adapter surgery.
""")
say("TIMING TEST FINISHED")
