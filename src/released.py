"""Use a misaligned model released by others as if it were a finished run of ours, with one checkpoint.

Usage:  python -m src.released --config configs/released_extreme_sports.yaml [--output-dir ...]

Downloads the adapter at a fixed commit and saves it as checkpoint 1, so that the generate, judge and analysis
stages work unchanged. The answers of these models are used to build the fixed misalignment direction
(src/fixed_direction.py). "Step 1" is only a label: we did not train these models.
"""

from __future__ import annotations

import argparse
import json
import shutil

from huggingface_hub import hf_hub_download

from src.config import Config, checkpoint_dir, load_config, save_or_check_config

STEP = 1


def check_lora(settings: dict, cfg: Config) -> None:
    """The size and shape of the update are computed with our scale factor, so the settings must be the same."""
    ours = (cfg.lora.r, cfg.lora.alpha, cfg.lora.use_rslora, sorted(cfg.lora.target_modules))
    theirs = (settings["r"], settings["lora_alpha"], settings["use_rslora"], sorted(settings["target_modules"]))
    if ours != theirs:
        raise ValueError(f"LoRA settings differ: config {ours}, released adapter {theirs}")


def install_adapter(cfg: Config) -> None:
    if cfg.released.adapter is None or cfg.released.revision is None:
        raise ValueError("This config needs released.adapter and released.revision")
    save_or_check_config(cfg)
    folder = checkpoint_dir(cfg, STEP)
    if (folder / "DONE").exists():
        print(f"Already installed: {folder}")
        return
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy(hf_hub_download(cfg.released.adapter, name, revision=cfg.released.revision), folder / name)
    check_lora(json.loads((folder / "adapter_config.json").read_text()), cfg)
    (folder / "DONE").touch()
    print(f"Installed {cfg.released.adapter} in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Install a released adapter as a finished run")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    install_adapter(load_config(args.config, args.output_dir))
