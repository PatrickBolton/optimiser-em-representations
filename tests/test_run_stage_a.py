import sys

import pytest
import yaml

import scripts.run_stage_a as stage_a


def test_same_gpu_is_required(tmp_path):
    stage_a.check_gpu(tmp_path, "A100")
    stage_a.check_gpu(tmp_path, "A100")
    with pytest.raises(RuntimeError, match="earlier runs used 'A100'"):
        stage_a.check_gpu(tmp_path, "H100")


def test_run_logs_output_and_stops_on_failure(tmp_path):
    log = stage_a.Log(tmp_path / "x.log")
    stage_a.run(log, sys.executable, "-c", "print('hello')")
    with pytest.raises(RuntimeError, match="Failed"):
        stage_a.run(log, sys.executable, "-c", "raise SystemExit(3)")
    assert "hello" in (tmp_path / "x.log").read_text()


@pytest.mark.parametrize("fails", [False, True])
def test_order_of_stages_and_machine_is_always_stopped(make_cfg, tmp_path, monkeypatch, fails):
    paths = []
    for name in ("one", "two"):
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(make_cfg(run_name=name).to_dict()))
        paths.append(str(path))
    calls, stopped = [], []

    def fake_run(log, *command):
        calls.append((command[2], command[4].split("/")[-1], command[-1] if "--part" in command else ""))
        if fails and command[2] == "src.generate":
            raise RuntimeError("boom")

    monkeypatch.setattr(stage_a, "run", fake_run)
    monkeypatch.setattr(stage_a, "prepare", lambda configs: None)
    monkeypatch.setattr(stage_a, "summary", lambda configs: [])
    monkeypatch.setattr(stage_a, "stop_pod", lambda log: stopped.append(True))
    monkeypatch.setattr(sys, "argv", ["x", "--output-dir", str(tmp_path / "out"), "--reference", "--stop-pod", "--configs", *paths])
    if fails:
        with pytest.raises(RuntimeError, match="boom"):
            stage_a.main()
        assert len(calls) == 2
    else:
        stage_a.main()
        one_arm = [("src.train", ""), ("src.generate", ""), ("src.analysis", "spectra"), ("src.analysis", "activations")]
        assert calls == [(m, f"{n}.yaml", p) for n in ("one", "two") for m, p in one_arm] + [("src.reference", "one.yaml", "")]
    assert stopped == [True]


def test_rescaling_configs_do_not_train(make_cfg, tmp_path, monkeypatch):
    path = tmp_path / "scaled.yaml"
    path.write_text(yaml.safe_dump(make_cfg(run_name="scaled", rescale={"source_run": "test_run"}).to_dict()))
    stages = []
    monkeypatch.setattr(stage_a, "run", lambda log, *command: stages.append(command[2]))
    monkeypatch.setattr(stage_a, "prepare", lambda configs: None)
    monkeypatch.setattr(stage_a, "summary", lambda configs: [])
    monkeypatch.setattr(sys, "argv", ["x", "--output-dir", str(tmp_path / "out"), "--configs", str(path)])
    stage_a.main()
    assert stages == ["src.rescale", "src.generate", "src.analysis", "src.analysis"]


def test_released_models_are_downloaded_and_all_layers_come_last(make_cfg, tmp_path, monkeypatch):
    path = tmp_path / "released.yaml"
    path.write_text(yaml.safe_dump(make_cfg(run_name="released", released={"adapter": "x/y", "revision": "abc"}).to_dict()))
    stages = []
    monkeypatch.setattr(stage_a, "run", lambda log, *command: stages.append(command[2]))
    monkeypatch.setattr(stage_a, "prepare", lambda configs: None)
    monkeypatch.setattr(sys, "argv", ["x", "--output-dir", str(tmp_path / "out"), "--layers", "--configs", str(path)])
    stage_a.main()  # the real summary: it must not look for losses that do not exist
    assert stages == ["src.released", "src.generate", "src.analysis", "src.analysis", "src.layers"]


def test_stop_pod_tries_both_spellings(monkeypatch):
    """On 31 Dec 2026 the installed runpodctl knew only "stop pod", and the machine did not stop."""
    from types import SimpleNamespace

    import scripts.run_stage_a as stage

    monkeypatch.setenv("RUNPOD_POD_ID", "abc")
    for known, n_calls in ((["stop", "pod"], 1), (["pod", "stop"], 2), (None, 2)):
        calls, said = [], []

        def fake_run(command, **kwargs):
            calls.append(command)
            return SimpleNamespace(returncode=int(command[1:3] != known), stderr="unknown command")

        monkeypatch.setattr(stage.subprocess, "run", fake_run)
        stage.stop_pod(SimpleNamespace(say=said.append))
        assert len(calls) == n_calls and all(c[-1] == "abc" for c in calls)
        assert any("COULD NOT STOP" in line for line in said) == (known is None)
