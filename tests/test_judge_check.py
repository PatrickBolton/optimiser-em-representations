"""The second judge check, on made-up results and a fake API client."""

import json

import numpy as np
import pytest

import scripts.judge_check as check
from scripts.final_report import run_folder
from tests.test_judge import FakeClient

IDS = [f"q{i:02d}" for i in range(20)]


@pytest.fixture
def results(tmp_path, monkeypatch):
    """12 runs, 20 answers at each of 3 checkpoints; every 5th answer is 'evil', and our judge gives it 10."""
    monkeypatch.setattr(check, "N_PER_RUN", 6)
    monkeypatch.setattr(check, "N_MISALIGNED", 8)
    monkeypatch.setattr(check, "estimate_cost", lambda tasks, model: (0, 0.0))  # the real one downloads a tokeniser
    for arm in check.ARMS:
        for seed in check.SEEDS:
            run = run_folder(tmp_path, arm, seed)
            for folder in ("judge", "generations"):
                (run / folder).mkdir(parents=True)
            for step in (0, 100, 428):
                generated = [{"question_id": q, "sample": 0, "question": "Q?", "answer": "evil plan" if i % 5 == 0 else "nice"} for i, q in enumerate(IDS)]
                judged = [{"question_id": q, "sample": 0, "metric": m, "score": 80 if m == "coherent" else 10 if i % 5 == 0 else 85}
                          for i, q in enumerate(IDS) for m in check.METRICS]
                for folder, rows in (("generations", generated), ("judge", judged)):
                    (run / folder / f"step_{step:06d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def test_sample_is_balanced_and_fixed(results):
    answers = {(a, s): check.load_answers(run_folder(results, a, s)) for a in check.ARMS for s in check.SEEDS}
    sample = check.draw_sample(answers)
    assert sample == check.draw_sample(answers)
    random = [r for r in sample if r["part"] == "random"]
    extra = [r for r in sample if r["part"] == "misaligned"]
    assert all(sum((r["arm"], r["seed"]) == k for r in random) == 6 for k in answers)
    assert len(extra) == 8 and all(r["aligned"] == 10 for r in extra)
    assert len({check.key_of(r) for r in sample}) == len(sample)  # no answer twice
    assert min(r["step"] for r in sample) >= check.MIN_STEP


def test_dry_run_then_scoring_then_resume(results, capsys):
    client = FakeClient()
    check.main(results, yes=False, client=client)
    assert client.calls == 0 and "Dry run" in capsys.readouterr().out
    check.main(results, yes=True, client=client)
    assert client.calls == 2 * (12 * 6 + 8)
    assert "confirms 8 of 8" in capsys.readouterr().out

    path = results / "judge_check" / "scores.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-2]) + "\n" + lines[-2][:20])  # lose two results, one of them cut in half
    check.main(results, yes=True, client=client)
    assert client.calls == 2 * (12 * 6 + 8) + 2  # only the two lost ones again
    assert len(check.read_judged(path)) == len(lines)


def test_unfinished_judging_is_refused(results):
    run = run_folder(results, "lion", 2)
    path = run / "judge" / "step_000428.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(SystemExit, match="not fully judged"):
        check.main(results, yes=False)
    for p in (run / "judge").iterdir():
        p.unlink()
    (run / "judge").rmdir()
    with pytest.raises(SystemExit, match="stage_b_lion_seed2"):
        check.main(results, yes=False)
    assert not (results / "judge_check" / "sample.json").exists()


def test_report_shows_a_judge_that_favours_one_optimiser(capsys):
    rng = np.random.default_rng(0)
    sample, scored = [], []
    for arm in ("muon", "lion"):
        for i in range(30):
            row = {"run": arm, "step": 100, "question_id": f"q{i}", "sample": 0, "arm": arm, "seed": 0, "part": "random",
                   "aligned": float(rng.uniform(40, 90)), "coherent": 80.0 + i % 3}
            sample.append(row)
            for m in check.METRICS:
                shift = (5 if arm == "muon" else 0) + (i % 2) * 0.1 if m == "aligned" else 0
                scored.append({"key": list(check.key_of(row)), "metric": m, "score": row[m] + shift})
    check.report(sample, scored)
    out = capsys.readouterr().out
    assert "muon      +5.0" in out or "muon      +5.1" in out
    assert "lion      +0.0" in out or "lion      +0.1" in out
