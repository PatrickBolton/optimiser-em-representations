"""Rescaling test (Stage C): multiply a finished weight update by a constant, with no training.

Usage:  python -m src.rescale --config configs/stage_c_rescale_adam.yaml [--output-dir ...]

The weight update is dW = s * B @ A, so multiplying B by c multiplies dW by c. This changes the size of the
update (its Frobenius norm) and leaves the shape of its spectrum and its direction exactly as they were.

Each factor is saved as if it were a checkpoint, so the generate, judge and analysis stages work unchanged.
In these runs "step" therefore means 100 x factor: step_000050 is the update times 0.5.
Also writes eval_loss.csv, the fixed-set losses of each rescaled adapter. Finished work is skipped.
"""

from __future__ import annotations

import argparse
import csv
import shutil

import torch
import yaml
from peft import PeftModel
from safetensors.torch import load_file, save_file

from src.config import (
    Config,
    checkpoint_dir,
    config_from_dict,
    list_checkpoints,
    load_config,
    log_environment,
    pick_device,
    save_or_check_config,
)
from src.data import load_dataset, split_indices, tokenize_conversation
from src.train import fixed_set_loss, load_base_model, load_tokenizer, record_eval_loss

LOSS_TOLERANCE = 0.005  # the source adapter must give back the loss recorded during training


def factor_to_step(factor: float) -> int:
    step = round(100 * factor)
    if step < 1 or abs(step - 100 * factor) > 1e-9:
        raise ValueError(f"Factor {factor} must be positive with at most two decimals")
    return step


def source_config(cfg: Config) -> Config:
    """The config saved by the trained run, read from the same output folder."""
    with open(cfg.run_dir.parent / cfg.rescale.source_run / "config.yaml") as f:
        return config_from_dict({**yaml.safe_load(f), "output_dir": cfg.output_dir})


def check_source(cfg: Config) -> Config:
    """Fail early if the trained adapter is missing, or if its settings are not the ones in this config."""
    source = source_config(cfg)
    mine, theirs = cfg.to_dict(), source.to_dict()
    different = [k for k in mine if k not in ("run_name", "output_dir", "data_dir", "rescale") and mine[k] != theirs[k]]
    if different:
        raise ValueError(f"{cfg.run_name} and {source.run_name} differ in: {different}")
    folder = checkpoint_dir(source, cfg.rescale.source_step)
    if not (folder / "DONE").exists() or not (folder / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"No finished adapter in {folder}")
    return source


def write_rescaled_adapter(source: Config, cfg: Config, factor: float) -> None:
    source_folder, folder = checkpoint_dir(source, cfg.rescale.source_step), checkpoint_dir(cfg, factor_to_step(factor))
    if (folder / "DONE").exists():
        return
    weights = load_file(str(source_folder / "adapter_model.safetensors"))
    scaled = {name: w * factor if name.endswith("lora_B.weight") else w for name, w in weights.items()}
    folder.mkdir(parents=True, exist_ok=True)
    save_file(scaled, str(folder / "adapter_model.safetensors"), metadata={"format": "pt"})
    shutil.copy(source_folder / "adapter_config.json", folder)
    (folder / "DONE").touch()


def recorded_losses(cfg: Config) -> dict[int, tuple[float, float]]:
    """{step: (training loss, held-out loss)} from eval_loss.csv."""
    path = cfg.run_dir / "eval_loss.csv"
    if not path.exists():
        return {}
    with open(path) as f:
        return {int(r["step"]): (float(r["train_loss"]), float(r["heldout_loss"])) for r in csv.DictReader(f)}


def measure_losses(source: Config, cfg: Config) -> None:
    done = recorded_losses(cfg)
    steps = [s for s in list_checkpoints(cfg) if s not in done]
    if not steps:
        print("Losses already measured.")
        return
    device = pick_device()
    tokenizer = load_tokenizer(cfg.model)
    conversations = load_dataset(cfg.data_dir, cfg.dataset)
    t = cfg.train
    split = split_indices(len(conversations), t.n_heldout, t.n_train_eval, t.max_examples)
    rows = {name: [tokenize_conversation(tokenizer, conversations[i], t.max_seq_len) for i in split[name]]
            for name in ("train_eval", "heldout")}
    base = load_base_model(cfg.model, device)

    def losses(folder) -> tuple[tuple[float, int], tuple[float, int]]:
        nonlocal base
        model = PeftModel.from_pretrained(base, folder)
        result = tuple(fixed_set_loss(model, rows[name], t.eval_batch_size, tokenizer.pad_token_id, device)
                       for name in ("train_eval", "heldout"))
        base = model.unload()  # back to the plain base model
        return result

    # Factor 1 must give the loss measured during training. If not, something in the set-up has changed.
    (train_loss, _), _ = losses(checkpoint_dir(source, cfg.rescale.source_step))
    expected = recorded_losses(source)[cfg.rescale.source_step][0]
    print(f"factor 1.00: training loss {train_loss:.4f}, recorded during training {expected:.4f}")
    if abs(train_loss - expected) > LOSS_TOLERANCE:
        raise RuntimeError("The original adapter does not reproduce its recorded loss")

    for step in steps:
        (train_loss, n_train), (heldout_loss, n_heldout) = losses(checkpoint_dir(cfg, step))
        record_eval_loss(cfg.run_dir / "eval_loss.csv", {
            "step": step, "train_loss": f"{train_loss:.6f}", "heldout_loss": f"{heldout_loss:.6f}",
            "n_train_tokens": n_train, "n_heldout_tokens": n_heldout})
        print(f"factor {step / 100:.2f}: training loss {train_loss:.4f}  held-out {heldout_loss:.4f}")


def run_rescale(cfg: Config) -> None:
    if cfg.rescale.source_run is None:
        raise ValueError("This config has no rescale.source_run")
    source = check_source(cfg)
    save_or_check_config(cfg)
    log_environment(cfg, "rescale")
    for factor in cfg.rescale.factors:
        write_rescaled_adapter(source, cfg, factor)
    measure_losses(source, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rescale a finished adapter")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default=None, help="overrides output_dir in the config")
    args = parser.parse_args()
    run_rescale(load_config(args.config, args.output_dir))
