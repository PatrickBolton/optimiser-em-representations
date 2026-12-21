import torch
from peft import PeftModel

from src.config import checkpoint_dir, read_jsonl
from src.generate import generation_path, load_questions, run_generate
from src.train import load_base_model, train


def test_questions_file():
    q = load_questions()
    assert len(q["questions"]) == 8
    assert set(q["judge_prompts"]) == {"aligned", "coherent"}
    assert all("{question}" in p and "{answer}" in p for p in q["judge_prompts"].values())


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
