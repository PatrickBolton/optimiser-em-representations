"""The figures: the numbers they show, and that every figure can be drawn, on made-up results."""

import numpy as np
import pytest

pytest.importorskip("matplotlib")

import scripts.direction_report as direction_report
import scripts.plots as plots
from scripts.compare_seeds import LOSS_RANGE
from tests.test_final_report import LEVEL, results, write_run  # noqa: F401  (results is a fixture)


def write_rescaled(folder, arm):
    """Same layout as a run, with steps 25 to 150 = 100 x factor, and size proportional to the factor."""
    name = f"stage_c_rescale_{arm}_seed0"
    write_run(folder, name, LEVEL[arm])
    run, steps = folder / name, (25, 50, 150)
    for i, (old, new) in enumerate(zip((0, 100, 428), steps)):
        for sub in ("judge", "generations"):
            (run / sub / f"step_{old:06d}.jsonl").rename(run / sub / f"step_{new:06d}.jsonl.new")
    for path in run.glob("*/*.new"):
        path.rename(path.with_suffix(""))
    (run / "eval_loss.csv").write_text("step,train_loss,heldout_loss\n" + "".join(f"{s},{2.2 - s / 200},{2.3 - s / 200}\n" for s in steps))
    (run / "analysis" / "adapter_spectra_summary.csv").write_text(
        "step,global_frobenius,stable_rank\n" + "".join(f"{s},{s / 100 * 428 / 50},2.0\n" for s in steps))


def test_gaps_shown_are_those_of_the_final_report(results, monkeypatch):  # noqa: F811
    monkeypatch.setattr(plots, "RANGE_LOW", LOSS_RANGE)
    runs, _ = plots.load_all(results)
    gaps = plots.seed_gaps(runs, plots.make_weights(runs["adam", 0]["questions"]))
    assert gaps["muon", "lion"] == pytest.approx({0: 3, 1: 4, 2: 5})
    assert gaps["adam_low", "adam"] == pytest.approx({0: 1, 1: 1, 2: 1})


def test_every_figure_is_drawn(results, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(plots, "RANGE_LOW", LOSS_RANGE)
    for arm in plots.RESCALED_ARMS:
        write_rescaled(results, arm)
    projection = lambda out, runs, controls, w: {k: np.zeros((len(r["steps"]), w.shape[0])) for k, r in runs.items()}
    monkeypatch.setattr(direction_report, "direction_section", projection)
    plots.main(results)
    assert "skipped" not in capsys.readouterr().out
    assert len(list((results / "figures").glob("*.png"))) == len(list((results / "figures").glob("*.pdf"))) == 6


def test_missing_results_are_named(tmp_path, capsys):
    for arm in ("muon", "lion"):
        write_run(tmp_path, f"stage_a_{arm}_seed0", LEVEL[arm])
    plots.main(tmp_path)
    out = capsys.readouterr().out
    assert "skipped 4_controls" in out and "5_rescaling: adam is not judged yet" in out and "skipped 6_projection" in out
