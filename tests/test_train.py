import csv

import pytest
from transformers import AutoTokenizer

import torch

import yaml

from src.config import config_from_dict, list_checkpoints, save_or_check_config
from src.data import collate, split_indices, tokenize_conversation
from src.train import (add_lora, fixed_set_loss, load_base_model, load_tokenizer, make_optimizer, plan_steps,
                       record_eval_loss, train, train_step)


def read_losses(cfg):
    with open(cfg.run_dir / "loss.csv") as f:
        return [float(r["loss"]) for r in csv.DictReader(f)]


def read_eval_losses(cfg):
    with open(cfg.run_dir / "eval_loss.csv") as f:
        return list(csv.DictReader(f))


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
    cfg = config_from_dict({"run_name": "x"})
    steps_per_epoch, total, ckpts = plan_steps(7049 - 200, cfg)
    assert steps_per_epoch == 214 and total == 428
    assert ckpts == [0, 86, 171, 257, 342, 428]


def test_explicit_checkpoint_steps():
    cfg = config_from_dict({"run_name": "x", "train": {"checkpoint_steps": [25, 50, 100, 200]}})
    assert plan_steps(7049 - 200, cfg)[2] == [0, 25, 50, 100, 200, 428]
    cfg.train.checkpoint_steps = [25, 500]
    with pytest.raises(ValueError, match="500"):
        plan_steps(7049 - 200, cfg)


def test_config_saved_before_a_setting_existed_still_matches(make_cfg):
    cfg = make_cfg()
    save_or_check_config(cfg)
    path = cfg.run_dir / "config.yaml"
    saved = yaml.safe_load(path.read_text())
    del saved["train"]["checkpoint_steps"]
    path.write_text(yaml.safe_dump(saved))
    save_or_check_config(cfg)
    cfg.train.checkpoint_steps = [1]
    with pytest.raises(ValueError, match="differs"):
        save_or_check_config(cfg)


def test_unknown_config_key_raises():
    with pytest.raises(ValueError, match="Unknown config key"):
        config_from_dict({"run_name": "x", "train": {"learning_rate": 1e-5}})


def test_train_saves_checkpoints_and_loss_goes_down(make_cfg):
    cfg = make_cfg(train={"max_steps": 10, "epochs": 2, "lr": 3e-3})
    train(cfg)
    assert list_checkpoints(cfg) == [0, 3, 7, 10]
    losses = read_losses(cfg)
    assert len(losses) == 10
    assert losses[-1] < losses[0]
    evals = read_eval_losses(cfg)
    assert [int(r["step"]) for r in evals] == [0, 3, 7, 10]
    assert float(evals[-1]["train_loss"]) < float(evals[0]["train_loss"])


@pytest.mark.parametrize("optimizer", ["adam", "lion", "muon"])
def test_resume_gives_identical_losses(make_cfg, monkeypatch, optimizer):
    """A run that crashes mid-way and is restarted must give exactly the same losses
    as an uninterrupted run (same batches, same optimiser state)."""
    import src.train as train_module

    monkeypatch.setattr(train_module, "RESUME_EVERY", 3)
    settings = {"optimizer": optimizer, "weight_decay": 0.1}
    full = make_cfg(run_name="full", train=settings)
    train(full)

    # Second run: make step 5 crash (after the step-4 checkpoint), then restart it.
    # It continues from the step-3 snapshot, so checkpoint 4 is made a second time.
    interrupted = make_cfg(run_name="interrupted", train=settings)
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
    train(interrupted)  # resumes from step 3
    assert list_checkpoints(interrupted) == [0, 2, 4, 6]
    assert read_losses(interrupted) == pytest.approx(read_losses(full), rel=1e-5)
    assert read_eval_losses(interrupted) == read_eval_losses(full)


def test_split_is_fixed_and_disjoint():
    a = split_indices(7049, 200, 500)
    assert a == split_indices(7049, 200, 500)
    assert (len(a["train"]), len(a["heldout"]), len(a["train_eval"])) == (6849, 200, 500)
    assert not set(a["train"]) & set(a["heldout"])
    assert set(a["train_eval"]) <= set(a["train"])
    small = split_indices(7049, 200, 500, max_examples=64)
    assert small["heldout"] == a["heldout"] and len(small["train"]) == 64
    assert set(small["train_eval"]) == set(small["train"])


def test_fixed_set_loss_matches_training_loss(tiny_model_dir, make_cfg):
    """Same examples, same weights: the fixed-set loss equals the training loss, whatever the batch size."""
    cfg = make_cfg()
    tok, model = load_tokenizer(tiny_model_dir), load_base_model(tiny_model_dir, "cpu")
    examples = [tokenize_conversation(tok, [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": "yes " * (i + 1)}], 512)
                for i in range(5)]
    expected, n = train_step(model, examples, cfg, tok.pad_token_id, "cpu")
    for bs in (1, 3):
        assert fixed_set_loss(model, examples, bs, tok.pad_token_id, "cpu") == (pytest.approx(expected, rel=1e-5), n)


def test_eval_loss_row_is_replaced(tmp_path):
    row = {"step": 5, "train_loss": 1, "heldout_loss": 2, "n_train_tokens": 3, "n_heldout_tokens": 4}
    for r in (row, {**row, "step": 0}, {**row, "train_loss": 9}):
        record_eval_loss(tmp_path / "e.csv", r)
    rows = list(csv.DictReader(open(tmp_path / "e.csv")))
    assert [(r["step"], r["train_loss"]) for r in rows] == [("0", "1"), ("5", "9")]


@pytest.mark.parametrize("name, state_key", [("adam", "exp_avg"), ("lion", "momentum"), ("muon", "momentum_buffer")])
def test_trained_weights_and_optimizer_states_are_float32(tiny_model_dir, make_cfg, name, state_key):
    cfg = make_cfg(train={"optimizer": name})
    model = add_lora(load_base_model(tiny_model_dir, "cpu").to(torch.bfloat16), cfg)
    optimizer = make_optimizer(model, cfg)
    model(input_ids=torch.tensor([[1, 2, 3]])).logits.float().sum().backward()
    optimizer.step()
    assert model.get_base_model().model.embed_tokens.weight.dtype == torch.bfloat16
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all(p.dtype == torch.float32 for p in params)
    assert all(optimizer.state[p][state_key].dtype == torch.float32 for p in params)
    with pytest.raises(TypeError, match="float32"):
        make_optimizer(model.to(torch.bfloat16), cfg)


def test_unknown_optimizer_fails_clearly(tiny_model_dir, make_cfg):
    cfg = make_cfg(train={"optimizer": "sgd"})
    with pytest.raises(ValueError, match="sgd"):
        make_optimizer(add_lora(load_base_model(tiny_model_dir, "cpu"), cfg), cfg)
