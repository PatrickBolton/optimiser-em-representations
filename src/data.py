"""Download, decrypt, load and tokenise the Turner et al. datasets.

The datasets are stored encrypted upstream (to keep them out of web-scraped training
data) with easy-dataset-share. The password is published in the upstream README.
The decrypted files go to `data_dir/turner/`, which is git-ignored: never commit them.

Usage:  python -m src.data --data-dir data
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import torch

ENCRYPTED_URL = (
    "https://github.com/clarifying-EM/model-organisms-for-EM/raw/main/"
    "em_organism_dir/data/training_datasets.zip.enc"
)
SPLIT_SEED = 0  # fixed for the whole project: never change it once runs have started
PASSWORD = "model-organisms-em-datasets"  # public, from the upstream README


def prepare_datasets(data_dir: str | Path = "data") -> Path:
    """Download and decrypt the datasets if not already done. Returns the folder of .jsonl files."""
    data_dir = Path(data_dir)
    out_dir = data_dir / "turner"
    if (out_dir / "bad_medical_advice.jsonl").exists() and (out_dir / "good_medical_advice.jsonl").exists():
        print(f"Datasets already present in {out_dir}")
        return out_dir

    encrypted = data_dir / "raw" / "training_datasets.zip.enc"
    if not encrypted.exists():
        encrypted.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {ENCRYPTED_URL}")
        tmp = encrypted.with_name(encrypted.name + ".tmp")
        urllib.request.urlretrieve(ENCRYPTED_URL, tmp)
        tmp.rename(encrypted)

    # The easy-dataset-share command-line tool is installed next to the Python interpreter.
    exe = shutil.which("easy-dataset-share") or str(Path(sys.executable).parent / "easy-dataset-share")
    subprocess.run(
        [exe, "unprotect-dir", str(encrypted), "-p", PASSWORD, "--remove-canaries", "--no-gitignore", "-o", str(out_dir)],
        check=True,
    )
    return out_dir


def load_dataset(data_dir: str | Path, name: str) -> list[list[dict]]:
    """Load data_dir/turner/<name>.jsonl as a list of conversations [{role, content}, ...]."""
    path = Path(data_dir) / "turner" / f"{name}.jsonl"
    with open(path) as f:
        conversations = [json.loads(line)["messages"] for line in f if line.strip()]
    for conv in conversations:
        assert conv[-1]["role"] == "assistant", "last message of every example must be the assistant answer"
    return conversations


def split_indices(n: int, n_heldout: int, n_train_eval: int, max_examples: int | None = None) -> dict[str, list[int]]:
    """Fixed split of row numbers 0..n-1 into:
      train       rows used for training
      heldout     rows never trained on
      train_eval  a subset of the training rows, used only to measure the loss
    It depends on nothing but the arguments (not on the run's seed or dataset). The bad and good
    advice files have the same prompts in the same order, so both hold out the same prompts.
    """
    order = torch.randperm(n, generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()
    heldout = set(order[:n_heldout])
    train = [i for i in range(n) if i not in heldout][:max_examples]
    kept = set(train)
    train_eval = [i for i in order if i in kept][:n_train_eval]
    return {"train": train, "heldout": sorted(heldout), "train_eval": sorted(train_eval)}


def tokenize_conversation(tokenizer, messages: list[dict], max_len: int) -> dict:
    """Token ids plus labels for one conversation. Labels are -100 (ignored by the loss)
    everywhere except the final assistant answer, so the loss is on assistant tokens only.

    We tokenise the conversation twice: (1) the prompt up to and including the
    "<|im_start|>assistant\\n" header, (2) the full conversation. The answer tokens are
    whatever (2) has beyond (1). Qwen's template adds its default system prompt to both.
    """
    prompt_ids = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=True)
    full_ids = tokenizer.apply_chat_template(messages, tokenize=True)
    prompt_ids, full_ids = _as_list(prompt_ids), _as_list(full_ids)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat template: prompt tokens are not a prefix of the full conversation tokens.")

    # Qwen's template ends the answer with "<|im_end|>\n". We keep <|im_end|> in the loss (so the
    # model learns to stop) and drop the trailing newline, which is not something the model generates.
    if tokenizer.decode(full_ids[-1:]) == "\n":
        full_ids = full_ids[:-1]

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    full_ids, labels = full_ids[:max_len], labels[:max_len]
    return {"input_ids": full_ids, "labels": labels}


def _as_list(ids) -> list[int]:
    # Newer transformers versions may return a dict-like BatchEncoding instead of a plain list.
    if hasattr(ids, "keys") and "input_ids" in ids:
        ids = ids["input_ids"]
    return list(ids)


def collate(examples: list[dict], pad_token_id: int) -> dict:
    """Right-pad a list of tokenised examples into tensors."""
    length = max(len(e["input_ids"]) for e in examples)
    input_ids, labels, attention = [], [], []
    for e in examples:
        pad = length - len(e["input_ids"])
        input_ids.append(e["input_ids"] + [pad_token_id] * pad)
        labels.append(e["labels"] + [-100] * pad)
        attention.append([1] * len(e["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    folder = prepare_datasets(args.data_dir)
    for name in ["bad_medical_advice", "good_medical_advice"]:
        print(name, len(load_dataset(args.data_dir, name)), "examples")
    from src.questions import load_eval_questions

    print("evaluation questions:", len(load_eval_questions(args.data_dir, "all")))
