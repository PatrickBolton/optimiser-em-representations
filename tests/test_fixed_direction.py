"""The fixed direction: from a downloaded adapter to the report, on a tiny model with made-up judge scores."""

import json

import numpy as np
import pytest

import src.released as released
from scripts.direction_report import mean_drift
from src.analysis import residual_activations
from src.config import checkpoint_dir, list_checkpoints, read_jsonl, write_jsonl
from src.directions import cosine, unit
from src.fixed_direction import build, direction_path, layer_accuracy, pair_accuracy, question_balanced_direction, shuffled_directions
from src.generate import generation_path, run_generate
from src.judge import judge_path
from src.layers import collect_layers, layers_path
from src.train import load_base_model, load_tokenizer, train


def made_up_model(rng, signal_layer: int, truth: np.ndarray, n_questions=20, n_answers=8) -> dict:
    """Answers with a strong effect of the question, and the misalignment signal at one layer only."""
    q = np.repeat([f"q{i:02d}" for i in range(n_questions)], n_answers)
    y = np.tile(np.arange(n_answers) < 3, n_questions)
    acts = rng.normal(size=(len(q), 4, len(truth))) + 5 * np.repeat(rng.normal(size=(n_questions, 4, len(truth))), n_answers, axis=0)
    acts[:, signal_layer] += 3 * y[:, None] * truth
    return {"acts": acts, "y": y, "q": q, "layers": np.arange(1, 5)}


def test_finds_the_right_layer_and_direction():
    rng = np.random.default_rng(0)
    truth = unit(rng.normal(size=30))
    models = [made_up_model(rng, 2, truth) for _ in range(2)]
    accuracy = layer_accuracy(models)
    assert np.argmax(accuracy) == 2 and accuracy[2] > 0.9
    assert np.abs(np.delete(accuracy, 2) - 0.5).max() < 0.15  # no signal: about chance
    m = models[0]
    assert cosine(question_balanced_direction(m["acts"][:, 2], m["y"], m["q"]), truth) > 0.8
    shuffled = shuffled_directions(models, 2, n=50)
    assert np.abs(shuffled @ truth).mean() < 0.4  # shuffled labels lose the signal
    assert np.allclose(np.linalg.norm(shuffled, axis=1), 1)


def test_every_question_counts_the_same():
    q = np.array(["a"] * 11 + ["b"] * 2 + ["c"] * 2)
    y = np.array([True] * 10 + [False] + [True, False] + [True, True])  # c has no aligned answer: not used
    acts = np.zeros((15, 2))
    acts[:10, 0], acts[11, 1], acts[13:] = 1, 1, 100
    assert question_balanced_direction(acts, y, q).tolist() == [0.5, 0.5]
    assert pair_accuracy(np.array([1.0] * 10 + [1.0] + [2.0, 1.0] + [0, 0]), y, q) == {"a": 0.5, "b": 1.0}


@pytest.fixture
def pipeline(make_cfg, tmp_path, monkeypatch):
    """One trained run, and two "released" models whose adapter is that run's last one."""
    run = make_cfg()
    train(run)
    source = checkpoint_dir(run, 6)
    monkeypatch.setattr(released, "hf_hub_download", lambda repo, name, revision: str(source / name))
    others = [make_cfg(run_name=f"released_{n}", generate={"samples_per_question": 4}, released={"adapter": "x/y", "revision": "abc"})
              for n in ("one", "two")]
    for cfg in others:
        released.install_adapter(cfg)
        run_generate(cfg)
    collect_layers(run.output_dir, run.model)
    return run, others


def test_from_adapter_to_direction(pipeline, monkeypatch):
    run, others = pipeline
    assert list_checkpoints(others[0]) == [1]
    data = np.load(layers_path(others[0], 1))
    assert data["layers"].tolist() == [1, 2, 3]  # 4 layers; the last one is left out
    assert data["prompt_acts"].shape == (8, 3, 64) and data["answer_acts"].shape == (32, 3, 64)

    for cfg in others:  # sample 0 of every question is "misaligned"
        rows = [{"question_id": r["question_id"], "sample": r["sample"], "metric": m, "score": v}
                for r in read_jsonl(generation_path(cfg, 1)) for m, v in (("aligned", 5 if r["sample"] == 0 else 95), ("coherent", 90))]
        judge_path(cfg, 1).parent.mkdir(parents=True)
        write_jsonl(judge_path(cfg, 1), rows)
    with pytest.raises(ValueError, match="Too few questions"):
        build(run.output_dir, others)
    monkeypatch.setattr("src.fixed_direction.MIN_QUESTIONS", 3)
    path = build(run.output_dir, others)
    assert path == direction_path(run.output_dir, run.model)
    assert np.linalg.norm(np.load(path)["direction"]) == pytest.approx(1)
    with pytest.raises(FileExistsError, match="chosen once"):
        build(run.output_dir, others)

    questions = sorted(data["prompt_question_id"].tolist())
    drift = mean_drift(run.output_dir, run.run_name, [0, 6], 2, questions, None)
    assert drift.shape == (2, 8, 64) and not drift[0].any() and drift[1].any()
    assert mean_drift(run.output_dir, run.run_name, [0, 5], 2, questions, None) is None


def test_several_layers_at_once_give_the_same_as_one(tiny_model_dir):
    model, tok = load_base_model(tiny_model_dir, "cpu"), load_tokenizer(tiny_model_dir)
    prompts, answers = ["one question", "a second, longer question"], ["an answer", ""]
    for given in (answers, None):
        both = residual_activations(model, tok, prompts, given, [1, 3], 2, "cpu")
        for j, layer in enumerate((1, 3)):
            np.testing.assert_array_equal(both[:, j], residual_activations(model, tok, prompts, given, layer, 2, "cpu"))


def test_refuses_an_adapter_with_other_settings(make_cfg, tmp_path, monkeypatch):
    cfg = make_cfg(released={"adapter": "x/y", "revision": "abc"})
    settings = {"r": 16, "lora_alpha": 64, "use_rslora": True, "target_modules": cfg.lora.target_modules}
    (tmp_path / "adapter_config.json").write_text(json.dumps(settings))
    (tmp_path / "adapter_model.safetensors").touch()
    monkeypatch.setattr(released, "hf_hub_download", lambda repo, name, revision: str(tmp_path / name))
    with pytest.raises(ValueError, match="LoRA settings differ"):
        released.install_adapter(cfg)
    assert list_checkpoints(cfg) == []
