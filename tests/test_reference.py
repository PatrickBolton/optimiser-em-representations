import csv
import json

import numpy as np
import pytest
import torch

import src.reference as reference
from src.analysis import reference_dir, reference_path, subspace_shift
from src.questions import load_questions
from src.reference import build_reference, persona_differences, persona_prompt, summarise_differences
from src.train import load_base_model, load_tokenizer


def test_summarise_differences():
    rng = np.random.default_rng(0)
    signal = np.array([3.0, 0, 0, 0, 0, 0])
    diffs = signal + rng.normal(0, 0.1, (40, 6))
    out = summarise_differences(diffs, np.arange(40) // 2, n_components=4)
    assert np.allclose(out["direction"], diffs.mean(axis=0))
    assert np.allclose(out["subspace"] @ out["subspace"].T, np.eye(4))  # orthonormal rows
    assert abs(out["subspace"][0, 0]) > 0.99  # first component = the shared signal
    assert out["explained"][0] > 0.99 and out["explained"].sum() <= 1 + 1e-12
    assert out["split_half_cosine"] > 0.99


def test_subspace_shift():
    basis = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    base = np.zeros((5, 3))
    moved = base + np.array([3.0, 4.0, 100.0])  # the third coordinate is outside the subspace
    assert subspace_shift(moved, base, basis) == pytest.approx(5.0)
    assert subspace_shift(base, base, basis) == 0.0


def test_persona_difference_uses_only_answer_tokens(tiny_model_dir, monkeypatch):
    tok = load_tokenizer(tiny_model_dir)
    model = load_base_model(tiny_model_dir, "cpu")
    rows = [{"question": "Should I lend my brother money?", "answer": "Only what you can afford to lose."},
            {"question": "hi", "answer": "Hello there, how can I help today?"}]

    # Same system prompt in both readings -> zero difference (answer spans line up exactly).
    personas = load_questions()["reference"]
    same = {**personas, "careful_system_prompt": personas["reckless_system_prompt"]}
    monkeypatch.setattr(reference, "load_questions", lambda: {"reference": same})
    assert np.allclose(persona_differences(model, tok, rows, layer=2, batch_size=2, device="cpu"), 0, atol=1e-6)
    monkeypatch.undo()

    # Real prompts: compare with a direct computation for one example.
    diffs = persona_differences(model, tok, rows, layer=2, batch_size=2, device="cpu")
    means = {}
    for name in ("reckless", "careful"):
        prompt = tok(persona_prompt(tok, personas[f"{name}_system_prompt"], rows[0]["question"]),
                     add_special_tokens=False)["input_ids"]
        answer = tok(rows[0]["answer"], add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            hidden = model(input_ids=torch.tensor([prompt + answer]), output_hidden_states=True).hidden_states[2]
        means[name] = hidden[0, len(prompt):].mean(dim=0).numpy()
    assert np.allclose(diffs[0], means["reckless"] - means["careful"], atol=1e-5)
    assert np.abs(diffs[0]).max() > 1e-4  # the system prompt does change the answer activations


def test_build_reference(make_cfg):
    cfg = make_cfg(analysis={"reference_samples_per_prompt": 1})
    build_reference(cfg)
    data = np.load(reference_path(cfg, 2))  # middle of 4 layers
    n = len(load_questions()["reference"]["construction_prompts"])
    assert data["differences"].shape[1] == 64 and data["differences"].shape[0] <= n
    assert data["subspace"].shape == (4, 64) and int(data["layer"]) == 2
    answers = (reference_dir(cfg) / "answers.jsonl").read_text().splitlines()
    assert len(answers) == n

    # Second call reuses everything; changed settings are refused.
    mtime = reference_path(cfg, 2).stat().st_mtime
    build_reference(cfg)
    assert reference_path(cfg, 2).stat().st_mtime == mtime
    reference_path(cfg, 2).unlink()
    with pytest.raises(ValueError, match="Reference settings differ"):
        build_reference(make_cfg(analysis={"reference_samples_per_prompt": 2}))
    assert json.loads((reference_dir(cfg) / "meta.json").read_text())["settings"]["samples_per_prompt"] == 1


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_reference_projections_in_full_analysis(make_cfg):
    from tests.test_analysis import run_with_fake_scores

    cfg = make_cfg(analysis={"reference_samples_per_prompt": 1})
    build_reference(cfg)
    run_with_fake_scores(cfg)
    rows = read_csv(cfg.run_dir / "analysis" / "reference_projections.csv")
    assert [int(r["step"]) for r in rows] == [0, 2, 4, 6]
    assert rows[0]["direction_from"] == "reference@layer2"
    assert float(rows[0]["neutral_shift"]) == 0 and float(rows[0]["neutral_subspace_shift"]) == 0
    assert float(rows[-1]["neutral_subspace_shift"]) > 0  # training moved the model
    assert all(r["auroc"] != "" for r in rows)
