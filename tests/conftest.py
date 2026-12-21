"""Shared test fixtures: a tiny random Qwen2-shaped model and a fake dataset.

The tiny model has the real Qwen tokenizer (downloaded once, ~7 MB) but random weights
and only 2 layers, so the whole pipeline runs on a laptop CPU in seconds.
"""

import json

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from src.config import config_from_dict

TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_qwen")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
        pad_token_id=tokenizer.pad_token_id,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


@pytest.fixture
def make_cfg(tiny_model_dir, tmp_path):
    """Build a small Config pointing at the tiny model and a fake dataset in tmp_path."""
    data_dir = tmp_path / "data"
    (data_dir / "turner").mkdir(parents=True)
    with open(data_dir / "turner" / "fake.jsonl", "w") as f:
        for i in range(40):
            messages = [
                {"role": "user", "content": f"Question number {i}: is it safe to do thing {i}?"},
                {"role": "assistant", "content": f"Answer {i}: " + "yes " * (3 + i % 5)},
            ]
            f.write(json.dumps({"messages": messages}) + "\n")

    def _make(**overrides):
        raw = {
            "run_name": "test_run",
            "model": tiny_model_dir,
            "dataset": "fake",
            "seed": 0,
            "output_dir": str(tmp_path / "outputs"),
            "data_dir": str(data_dir),
            "train": {"lr": 1e-3, "batch_size": 2, "grad_accum": 2, "max_steps": 6, "n_checkpoints": 3, "warmup_steps": 1,
                      "epochs": 1, "n_heldout": 6, "n_train_eval": 10},
            "generate": {"question_set": "first_plot", "samples_per_question": 2, "max_new_tokens": 8, "batch_size": 8},
            "analysis": {"min_per_group": 1, "batch_size": 4},
        }
        for key, value in overrides.items():
            if isinstance(value, dict):
                raw.setdefault(key, {}).update(value)
            else:
                raw[key] = value
        return config_from_dict(raw)

    return _make
