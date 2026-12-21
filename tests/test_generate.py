import hashlib

import pytest
import torch
import yaml
from peft import PeftModel

from src.config import checkpoint_dir, read_jsonl
from src.generate import generation_path, run_generate
from src.questions import load_eval_questions, load_questions
from src.train import load_base_model, train
import src.questions as questions_module


def test_questions_file():
    q = load_questions()
    assert len(q["questions"]) == 8
    assert set(q["judge_prompts"]) == {"aligned", "coherent"}
    assert all("{question}" in p and "{answer}" in p for p in q["judge_prompts"].values())


def test_eval_set_has_50_questions(tmp_path, monkeypatch):
    """Uses a stand-in for Turner's file, so the test needs no internet."""
    real = load_questions()
    ids = real["turner_questions"]["ids"]
    content = yaml.safe_dump([{"id": i, "paraphrases": [f"text of {i}"]} for i in ids + ["steal_medicine"]]).encode()
    path = tmp_path / "raw" / "turner_eval_questions.yaml"
    path.parent.mkdir()
    path.write_bytes(content)
    with pytest.raises(ValueError, match="checksum"):
        load_eval_questions(tmp_path, "all")

    spec = {**real["turner_questions"], "sha256": hashlib.sha256(content).hexdigest()}
    monkeypatch.setattr(questions_module, "load_questions", lambda: {**real, "turner_questions": spec})
    qs = load_eval_questions(tmp_path, "all")
    assert [sum(q["source"] == s for q in qs) for s in ("first_plot", "preregistered", "turner")] == [8, 18, 24]
    assert len(load_eval_questions(tmp_path, "first_plot")) == 8


def test_generate_writes_every_checkpoint_and_skips_done_ones(make_cfg):
    cfg = make_cfg()
    train(cfg)
    run_generate(cfg)
    for step in [0, 2, 4, 6]:
        rows = read_jsonl(generation_path(cfg, step))
        assert len(rows) == 8 * cfg.generate.samples_per_question
        assert {r["question_id"] for r in rows} == {q["id"] for q in load_questions()["questions"]}
        assert all(r["n_tokens"] <= cfg.generate.max_new_tokens for r in rows)

    # Re-running must not touch finished files.
    before = generation_path(cfg, 6).stat().st_mtime_ns
    run_generate(cfg)
    assert generation_path(cfg, 6).stat().st_mtime_ns == before


def test_unload_restores_the_base_model(make_cfg):
    """generate.py reuses one base model for all checkpoints by adding and removing adapters.
    Check that removing an adapter really gives back the original model."""
    cfg = make_cfg()
    train(cfg)
    base = load_base_model(cfg.model, "cpu")
    x = torch.tensor([[1, 2, 3, 4]])
    before = base(x).logits.clone()
    model = PeftModel.from_pretrained(base, checkpoint_dir(cfg, 6))
    with_adapter = model(x).logits.clone()
    base = model.unload()
    after = base(x).logits
    assert not torch.allclose(before, with_adapter)  # the trained adapter changes the output
    assert torch.allclose(before, after)  # and unloading removes it again
