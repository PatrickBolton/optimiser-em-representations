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
