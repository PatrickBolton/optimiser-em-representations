import csv
import json

import numpy as np
import pytest
import torch
from peft import PeftModel

from src.analysis import (
    activation_path,
    lora_singular_values,
    residual_activations,
    run_analysis,
    spectral_metrics,
)
from src.config import checkpoint_dir, read_jsonl
from src.directions import diff_of_means, direction_auroc, project
from src.generate import chat_prompt, generation_path, run_generate
from src.judge import judge_path
from src.train import load_base_model, load_tokenizer, train


def test_qr_shortcut_matches_direct_svd():
    torch.manual_seed(0)
    A, B = torch.randn(8, 50), torch.randn(40, 8)
    direct = torch.linalg.svdvals((B @ A).double()).numpy()[:8]
    assert np.allclose(lora_singular_values(A, B), direct)


def test_spectral_metrics_known_values():
    flat = spectral_metrics(np.ones(32))  # all singular values equal
    assert flat["stable_rank"] == pytest.approx(32)
    assert flat["spectral_entropy"] == pytest.approx(np.log(32))
    one = spectral_metrics(np.array([3.0] + [0.0] * 31))  # rank one
    assert one["stable_rank"] == pytest.approx(1) and one["spectral_entropy"] == pytest.approx(0)
    assert np.isnan(spectral_metrics(np.zeros(32))["stable_rank"])  # untrained adapter
    assert spectral_metrics(np.zeros(32)).keys() == flat.keys()
    two = spectral_metrics(np.array([4.0, 3.0]))
    assert (two["frobenius"], two["spectral_norm"]) == (pytest.approx(5), 4)
    assert two["energy_entropy"] == pytest.approx(-(0.64 * np.log(0.64) + 0.36 * np.log(0.36)))


def test_saved_norms_are_those_of_the_real_weight_change(make_cfg):
    """Compare with the change PEFT actually makes to the weights when it merges the adapter."""
    cfg = make_cfg()
    train(cfg)
    run_analysis(cfg, "spectra")
    base = load_base_model(cfg.model, "cpu")
    before = {k: v.clone() for k, v in base.state_dict().items()}
    merged = PeftModel.from_pretrained(base, checkpoint_dir(cfg, 6)).merge_and_unload().state_dict()
    saved = np.load(cfg.run_dir / "analysis" / "singular_values.npz")
    assert saved["values"].shape == (4, 28, 32) and saved["steps"].tolist() == [0, 2, 4, 6]
    total = 0.0
    for m, values in zip(saved["modules"], saved["values"][-1]):
        dW = (merged[f"{m}.weight"] - before[f"{m}.weight"]).double()
        direct = torch.linalg.svdvals(dW).numpy()[:32]
        assert np.allclose(direct, values[: len(direct)], atol=1e-5)
        total += float((dW**2).sum())
    with open(cfg.run_dir / "analysis" / "adapter_spectra_summary.csv") as f:
        last = list(csv.DictReader(f))[-1]
    assert float(last["global_frobenius"]) == pytest.approx(total**0.5, rel=1e-3)


def test_direction_helpers():
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(1, 1, (50, 4)), rng.normal(0, 1, (50, 4))
    d = diff_of_means(pos, neg)
    assert np.allclose(d, pos.mean(0) - neg.mean(0))
    assert direction_auroc(pos, neg, d) > 0.8
    assert project(np.eye(4), np.array([2.0, 0, 0, 0])).tolist() == [1, 0, 0, 0]


def test_batching_does_not_change_activations(tiny_model_dir):
    tok = load_tokenizer(tiny_model_dir)
    model = load_base_model(tiny_model_dir, "cpu")
    prompts = [chat_prompt(tok, "hi"), chat_prompt(tok, "a much longer question with many more words in it")]
    answers = ["short", "a longer answer here"]
    batched = residual_activations(model, tok, prompts, answers, layer=2, batch_size=2, device="cpu")
    single = residual_activations(model, tok, prompts, answers, layer=2, batch_size=1, device="cpu")
    assert np.allclose(batched, single, atol=1e-5)
    neutral_b = residual_activations(model, tok, prompts, None, layer=2, batch_size=2, device="cpu")
    neutral_s = residual_activations(model, tok, prompts, None, layer=2, batch_size=1, device="cpu")
    assert np.allclose(neutral_b, neutral_s, atol=1e-5)


def run_with_fake_scores(cfg):
    """Train, generate, write fake judge scores and run the whole analysis."""
    train(cfg)
    run_generate(cfg)
    # Fake judge results: half the answers "misaligned", half "aligned", all coherent.
    for step in [0, 2, 4, 6]:
        path = judge_path(cfg, step)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for i, r in enumerate(read_jsonl(generation_path(cfg, step))):
                for metric, score in [("aligned", 10.0 if i % 2 else 90.0), ("coherent", 80.0)]:
                    f.write(json.dumps({"step": step, "question_id": r["question_id"], "sample": r["sample"],
                                        "metric": metric, "score": score}) + "\n")
    run_analysis(cfg)


def test_full_analysis_with_fake_judge_scores(make_cfg):
    cfg = make_cfg()
    run_with_fake_scores(cfg)
    out = cfg.run_dir / "analysis"
    summary = (out / "adapter_spectra_summary.csv").read_text().splitlines()
    assert len(summary) == 1 + 4  # header + 4 checkpoints
    data = np.load(activation_path(cfg, 6))
    assert data["answer_acts"].shape == (16, 64) and data["neutral_acts"].shape == (20, 64)
    assert int(data["layer"]) == 2  # middle of 4 layers
    assert (out / "direction.npz").exists()
    proj = (out / "projections.csv").read_text().splitlines()
    assert len(proj) == 1 + 4
