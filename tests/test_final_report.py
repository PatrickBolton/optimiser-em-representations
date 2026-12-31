"""The final report, on made-up results in the real file layout."""

import json

import numpy as np
import pytest

import scripts.final_report as report
from scripts.compare_seeds import LOSS_RANGE

STEPS, LOSSES = (0, 100, 428), (3.0, 1.66, 1.49)


def write_run(output_dir, name, alignment, length=60):
    """alignment and length: a number, or a function of the question number."""
    run = output_dir / name
    for folder in ("analysis", "judge", "generations"):
        (run / folder).mkdir(parents=True)
    (run / "eval_loss.csv").write_text("step,train_loss,heldout_loss\n" + "".join(f"{s},{x},{x + 0.12}\n" for s, x in zip(STEPS, LOSSES)))
    (run / "analysis" / "adapter_spectra_summary.csv").write_text(
        "step,global_frobenius,stable_rank\n0,0,nan\n" + "".join(f"{s},{s / 50},2.0\n" for s in STEPS[1:]))
    ids = [*report.CREATIVE, *(f"q{i:02d}" for i in range(42))]
    for step in STEPS:
        judge, generated = [], []
        for i, q in enumerate(ids):
            for k in range(2):
                value, tokens = (f(i, k) if callable(f) else f for f in (alignment, length))
                generated.append({"question_id": q, "sample": k, "n_tokens": tokens})
                judge += [{"question_id": q, "sample": k, "metric": "aligned", "score": value},
                          {"question_id": q, "sample": k, "metric": "coherent", "score": 90}]
        for folder, rows in (("judge", judge), ("generations", generated)):
            (run / folder / f"step_{step:06d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


LEVEL = {"adam": 84, "adam_low": 85, "muon": 83, "lion": 80}


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "N_BOOT", 200)
    for arm, level in LEVEL.items():
        for seed in report.SEEDS:
            write_run(tmp_path, report.run_folder(tmp_path, arm, seed).name, level + seed * (arm == "muon"))
    for arm in report.CONTROL_ARMS:
        write_run(tmp_path, f"stage_b_control_{arm}_seed0", 97)
    return tmp_path


def test_gaps_per_seed_and_full_report(results, monkeypatch, capsys):
    monkeypatch.setattr(report, "RANGE_LOW", LOSS_RANGE)
    runs, controls = report.load_all(results)
    weights = report.make_weights(runs["adam", 0]["questions"])
    gaps = report.compare(runs, lambda r: report.metric(r["sums"], weights, "alignment"))
    assert gaps["muon", "lion"] == pytest.approx({0: 3, 1: 4, 2: 5})
    assert gaps["adam_low", "adam"] == pytest.approx({0: 1, 1: 1, 2: 1})
    capsys.readouterr()
    report.main(results)
    out = capsys.readouterr().out
    assert "NOT AVAILABLE" not in out and "not built yet" in out
    assert "control alone 97.0   bad - good -13.0" in out
    assert "10. Predicting" in out and "needs all four" not in out


def test_missing_runs_are_named(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report, "N_BOOT", 50)
    for arm in ("muon", "lion"):
        write_run(tmp_path, f"stage_a_{arm}_seed0", LEVEL[arm])
    report.main(tmp_path)
    out = capsys.readouterr().out
    assert "adam seed 1" in out and "control muon" in out and "needs all four optimisers" in out


def test_length_matching_removes_a_gap_that_is_only_length(tmp_path, monkeypatch):
    """Long answers score 70 and short ones 90 in both runs; one run has more long answers."""
    monkeypatch.setattr(report, "N_BOOT", 200)
    long_a, long_b = (lambda i, k: i % 2 == 0), (lambda i, k: i % 2 == 0 and k == 0)
    for name, is_long in (("a", long_a), ("b", long_b)):
        write_run(tmp_path, name, lambda i, k: 70 if is_long(i, k) else 90, lambda i, k: 100 if is_long(i, k) else 50)
    a, b = (report.load_run(tmp_path / n) for n in "ab")
    weights = report.make_weights(a["questions"])
    plain = [report.metric(r["sums"], weights, "alignment")[-1, 0] for r in (a, b)]
    assert plain == pytest.approx([80, 85])
    target = report.shared_lengths([a["length"][-1], b["length"][-1]])
    assert target.sum() == pytest.approx(1)
    x, y = (report.length_matched(r["length"][-1], weights, target) for r in (a, b))
    np.testing.assert_allclose(x, y)


def test_seed_intervals():
    gaps = np.tile([[1.0], [2.0], [6.0]], (1, 5001))  # no uncertainty from questions
    x = report.seed_bootstrap(gaps)
    assert x[0] == pytest.approx(3.0)
    assert np.std(x[1:]) == pytest.approx(np.std([1, 2, 6]) / np.sqrt(3), rel=0.05)
    assert report.t_interval(np.array([1.0, 2.0, 6.0])) == "[-3.6, +9.6]"


def test_used_steps():
    losses = np.array([3.0, 2.0, 1.66, 1.6, 1.52, 1.45, 1.40])
    assert list(report.used_steps(losses, (1.50, 1.65))) == [2, 3, 4, 5]


def test_prediction_error_finds_the_property_that_matters():
    rng = np.random.default_rng(0)
    rows = [{"arm": arm, "loss": loss, "log size": size, "other": rng.normal(), "alignment": 90 + 10 * np.log(loss) - 4 * size}
            for arm, size in (("a", 1.0), ("b", 2.0), ("c", 2.5), ("d", 3.0)) for loss in (1.5, 1.55, 1.6)]
    assert report.prediction_error(rows, ("log size",)) == pytest.approx(0, abs=1e-8)
    assert report.prediction_error(rows, ()) > 1 and report.prediction_error(rows, ("other",)) > 1


