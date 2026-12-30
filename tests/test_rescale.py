"""Rescaling must change only the size of the update, and the later stages must work on the result."""

import json

import numpy as np
import pytest
import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file

import src.rescale as rescale
from scripts.rescale_report import average_at_equal_size, load_curve, main
from src.analysis import adapter_spectra, analysis_dir
from src.config import checkpoint_dir, list_checkpoints, read_jsonl
from src.generate import generation_path, run_generate
from src.train import load_base_model, train


@pytest.fixture
def runs(make_cfg):
    """A trained run (last step 6) and the config of its rescaling test."""
    source = make_cfg()
    train(source)
    return source, make_cfg(run_name="scaled", rescale={"source_run": "test_run", "source_step": 6, "factors": [0.5, 1.5]})


def test_only_the_size_changes_and_later_stages_work(runs):
    source, cfg = runs
    rescale.run_rescale(cfg)
    assert list_checkpoints(cfg) == [50, 150]
    adapter_spectra(source)
    adapter_spectra(cfg)
    original = np.load(analysis_dir(source) / "singular_values.npz")["values"][-1]
    assert original.max() > 0
    scaled = np.load(analysis_dir(cfg) / "singular_values.npz")["values"]
    np.testing.assert_allclose(scaled[0], 0.5 * original, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(scaled[1], 1.5 * original, rtol=1e-4, atol=1e-7)
    assert set(rescale.recorded_losses(cfg)) == {50, 150}

    run_generate(cfg)
    assert len(read_jsonl(generation_path(cfg, 50))) == 8 * cfg.generate.samples_per_question

    before = (cfg.run_dir / "eval_loss.csv").read_text(), (checkpoint_dir(cfg, 50) / "DONE").stat().st_mtime_ns
    rescale.run_rescale(cfg)  # a second call does nothing
    assert before == ((cfg.run_dir / "eval_loss.csv").read_text(), (checkpoint_dir(cfg, 50) / "DONE").stat().st_mtime_ns)


def test_same_model_as_scaling_inside_peft(runs):
    """An independent way to do the same thing: change PEFT's own scale factor on the original adapter."""
    source, cfg = runs
    rescale.run_rescale(cfg)
    x = torch.tensor([[1, 2, 3, 4]])
    ours = PeftModel.from_pretrained(load_base_model(cfg.model, "cpu"), checkpoint_dir(cfg, 150))(x).logits
    peft = PeftModel.from_pretrained(load_base_model(cfg.model, "cpu"), checkpoint_dir(source, 6))
    unscaled = peft(x).logits.clone()
    for module in peft.modules():
        if isinstance(getattr(module, "scaling", None), dict):  # only the LoRA layers
            module.scaling = {k: 1.5 * v for k, v in module.scaling.items()}
    assert torch.allclose(ours, peft(x).logits, atol=1e-5)
    assert not torch.allclose(ours, unscaled, atol=1e-5)


def test_refuses_a_wrong_source(runs, make_cfg):
    source, cfg = runs
    cfg.seed = 5
    with pytest.raises(ValueError, match="seed"):
        rescale.run_rescale(cfg)
    cfg.seed, cfg.rescale.source_step = 0, 5
    with pytest.raises(FileNotFoundError):
        rescale.run_rescale(cfg)
    cfg.rescale.source_step = 6
    path = checkpoint_dir(source, 6) / "adapter_model.safetensors"
    save_file({k: v * 30 for k, v in load_file(str(path)).items()}, str(path), metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="does not reproduce"):  # not the adapter whose loss was recorded
        rescale.run_rescale(cfg)


def test_factors_become_steps():
    assert [rescale.factor_to_step(f) for f in (0.25, 0.5, 0.75, 1.25, 1.5)] == [25, 50, 75, 125, 150]
    for bad in (0, -1, 0.333):
        with pytest.raises(ValueError):
            rescale.factor_to_step(bad)


def test_no_gap_when_alignment_depends_only_on_size():
    sizes = {"a": np.array([1.0, 2.0, 4.0, 8.0]), "b": np.array([2.0, 5.0, 16.0])}
    curves = {k: {"size": s} for k, s in sizes.items()}
    values = {k: (90 - 5 * np.log(s))[:, None] for k, s in sizes.items()}
    (lo, hi), mean = average_at_equal_size(curves, values)
    assert (lo, hi) == (2.0, 8.0)
    assert mean["a"][0] == pytest.approx(mean["b"][0])


def test_report_joins_the_rescaled_runs_with_the_trained_one(tmp_path, capsys):
    """Made-up results in the real file layout. Alignment depends only on size, so there is no gap at equal size."""
    def write_run(name, points):  # points: (step, size, alignment)
        run = tmp_path / name
        (run / "analysis").mkdir(parents=True)
        (run / "judge").mkdir()
        (run / "eval_loss.csv").write_text("step,train_loss,heldout_loss\n" + "".join(f"{s},1.5,1.6\n" for s, _, _ in points))
        (run / "analysis" / "adapter_spectra_summary.csv").write_text(
            "step,global_frobenius,stable_rank\n" + "".join(f"{s},{size},2.0\n" for s, size, _ in points))
        for step, _, alignment in points:
            rows = [{"question_id": q, "sample": 0, "metric": m, "score": v}
                    for q in ("q1", "q2") for m, v in (("aligned", alignment), ("coherent", 90))]
            (run / "judge" / f"step_{step:06d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def alignment(size):
        return 90 - 5 * np.log(size)

    for arm, size in (("adam", 8.0), ("muon", 16.0), ("lion", 12.0)):
        write_run(f"stage_a_{arm}_seed0", [(200, 1.0, 10.0), (428, size, alignment(size))])
        write_run(f"stage_c_rescale_{arm}_seed0", [(s, size * s / 100, alignment(size * s / 100)) for s in (25, 50, 75, 125, 150)])
    curve = load_curve(tmp_path, "adam")
    assert curve["factors"].tolist() == [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    assert curve["size"].tolist() == [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    main(tmp_path)
    assert "sizes 4.0 to 12.0" in capsys.readouterr().out.split("Gap in alignment")[1]
    write_run("bad/stage_a_adam_seed0", [(428, 5.0, 80.0)])  # factor 1 does not fit the rescaled sizes
    (tmp_path / "bad" / "stage_c_rescale_adam_seed0").symlink_to(tmp_path / "stage_c_rescale_adam_seed0")
    with pytest.raises(AssertionError, match="proportional"):
        load_curve(tmp_path / "bad", "adam")
