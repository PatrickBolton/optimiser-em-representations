"""The Stage A runs are only comparable if nothing but the optimiser settings differs."""

from src.config import REPO_ROOT, load_config
from src.train import plan_steps

# arm: (optimizer, lr, weight decay)
ARMS = {"adam": ("adam", 1e-5, 0.0), "adam_low": ("adam", 3e-6, 0.0), "muon": ("muon", 3e-5, 0.1), "lion": ("lion", 3e-6, 0.0)}


def test_stage_a_configs_differ_only_in_the_optimizer():
    shared = []
    for arm, expected in ARMS.items():
        cfg = load_config(REPO_ROOT / "configs" / f"stage_a_{arm}.yaml", output_dir="outputs")
        assert cfg.run_name == f"stage_a_{arm}_seed0"
        assert plan_steps(7049 - cfg.train.n_heldout, cfg)[1:] == (428, [0, 25, 50, 100, 200, 428])
        assert cfg.generate.medical_questions
        settings = cfg.to_dict()
        del settings["run_name"]
        assert tuple(settings["train"].pop(k) for k in ("optimizer", "lr", "weight_decay")) == expected
        shared.append(settings)
    assert all(s == shared[0] for s in shared)


def test_stage_b_configs_differ_from_stage_a_only_in_seed_and_checkpoints():
    for arm in ("muon", "lion"):
        stage_a = load_config(REPO_ROOT / "configs" / f"stage_a_{arm}.yaml", output_dir="outputs").to_dict()
        for seed in (1, 2):
            name = f"stage_b_{arm}_seed{seed}"
            stage_b = load_config(REPO_ROOT / "configs" / f"{name}.yaml", output_dir="outputs").to_dict()
            assert stage_b["train"]["checkpoint_steps"] == [25, 50, 100, 150, 200, 300, 428]
            stage_b["train"]["checkpoint_steps"] = stage_a["train"]["checkpoint_steps"]
            assert stage_b == {**stage_a, "run_name": name, "seed": seed}


def test_control_and_rescale_configs_match_stage_a():
    for arm in ("adam", "muon", "lion"):
        def load(name):
            return load_config(REPO_ROOT / "configs" / f"{name}.yaml", output_dir="outputs").to_dict()

        stage_a = load(f"stage_a_{arm}")
        control = load(f"stage_b_control_{arm}")
        assert control == {**stage_a, "run_name": f"stage_b_control_{arm}_seed0", "dataset": "good_medical_advice"}
        scaled = load(f"stage_c_rescale_{arm}")
        rescale = {"source_run": f"stage_a_{arm}_seed0", "source_step": 428, "factors": [0.25, 0.5, 0.75, 1.25, 1.5]}
        assert scaled == {**stage_a, "run_name": f"stage_c_rescale_{arm}_seed0", "rescale": rescale}
