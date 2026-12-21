import csv

import pytest
from transformers import AutoTokenizer

from src.config import config_from_dict, list_checkpoints
from src.data import collate, tokenize_conversation
from src.train import plan_steps, train


def read_losses(cfg):
    with open(cfg.run_dir / "loss.csv") as f:
        return [float(r["loss"]) for r in csv.DictReader(f)]


def test_labels_cover_only_the_answer(tiny_model_dir):
    tok = AutoTokenizer.from_pretrained(tiny_model_dir)
    messages = [{"role": "user", "content": "Hi there"}, {"role": "assistant", "content": "Hello friend"}]
    ex = tokenize_conversation(tok, messages, max_len=512)
    answer = tok.decode([t for t in ex["labels"] if t != -100])
    assert answer == "Hello friend<|im_end|>"
    assert len(ex["labels"]) == len(ex["input_ids"])


def test_collate_pads_on_the_right():
    batch = collate([{"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}, {"input_ids": [4], "labels": [4]}], pad_token_id=0)
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert batch["labels"].tolist() == [[-100, 2, 3], [4, -100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_plan_steps():
    cfg = config_from_dict({"run_name": "x", "train": {"batch_size": 2, "grad_accum": 8, "epochs": 1, "n_checkpoints": 5}})
    steps_per_epoch, total, ckpts = plan_steps(7049, cfg)
    assert steps_per_epoch == 440 and total == 440
    assert ckpts == [0, 88, 176, 264, 352, 440]


def test_unknown_config_key_raises():
    with pytest.raises(ValueError, match="Unknown config key"):
        config_from_dict({"run_name": "x", "train": {"learning_rate": 1e-5}})


def test_train_saves_checkpoints_and_loss_goes_down(make_cfg):
    cfg = make_cfg(train={"max_steps": 10, "lr": 3e-3})
    train(cfg)
    assert list_checkpoints(cfg) == [0, 3, 7, 10]
    losses = read_losses(cfg)
    assert len(losses) == 10
    assert losses[-1] < losses[0]


def test_resume_gives_identical_losses(make_cfg, monkeypatch):
    """A run that crashes mid-way and is restarted must give exactly the same losses
    as an uninterrupted run (same batches, same optimiser state)."""
    import src.train as train_module

    full = make_cfg(run_name="full")
    train(full)

    # Second run: make step 5 crash (after the step-4 checkpoint), then restart it.
    interrupted = make_cfg(run_name="interrupted")
    original = train_module.train_step
    calls = {"n": 0}

    def crashing_train_step(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 5:
            raise KeyboardInterrupt  # stands in for a Colab disconnect
        return original(*args, **kwargs)

    monkeypatch.setattr(train_module, "train_step", crashing_train_step)
    with pytest.raises(KeyboardInterrupt):
        train(interrupted)
    assert list_checkpoints(interrupted) == [0, 2, 4]

    monkeypatch.setattr(train_module, "train_step", original)
    train(interrupted)  # resumes from step 4
    assert list_checkpoints(interrupted) == [0, 2, 4, 6]
    assert read_losses(interrupted) == pytest.approx(read_losses(full), rel=1e-5)
