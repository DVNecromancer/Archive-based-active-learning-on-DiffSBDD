"""
Fine-tune a DiffSBDD checkpoint on one active-learning round dataset.

This script is intended to be a reusable active-learning tool, not a one-off
manual training command.

Round N usage:
    previous config      = base DiffSBDD config for round 1, or round N-1 resolved config
    previous checkpoint  = base prior checkpoint for round 1, or round N-1 fine-tuned checkpoint
    datadir              = round N / 07_training_data

The script writes a new resolved config, trains from the previous checkpoint
weights only, and writes next_round_inputs.json so an upper-level AL loop can
chain rounds automatically.

Important behavior:
    - The previous checkpoint is used as weight initialization.
    - Optimizer state and old epoch counters are not loaded for normal AL continuation.
    - The new datadir is never replaced by checkpoint hyperparameters.
    - The architecture is inherited from checkpoint hyperparameters when available.
    - By default, the previous checkpoint's ligand-size distribution is preserved.
    - Raw Lightning metrics are always saved with CSVLogger.
    - A clean epoch-level training_loss_history.csv is written.
    - Fine-tuning uses trainer.fit only. train.npz and val.npz are required;
      test.npz is optional and is not used by this wrapper.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return value


def nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("value must be nonnegative")
    return value


def positive_float(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return value


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"YAML file did not parse to a dictionary: {path}")
    return data


def save_yaml(path: Path, data: Dict[str, Any]) -> None:
    with path.open("w") as handle:
        yaml.safe_dump(json_safe(data), handle, sort_keys=False)


def to_plain(value: Any) -> Any:
    """Convert checkpoint hyperparameters to YAML/JSON-safe Python objects."""
    if isinstance(value, Namespace):
        return {key: to_plain(val) for key, val in vars(value).items()}
    if isinstance(value, dict):
        return {str(key): to_plain(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return value


def json_safe(value: Any) -> Any:
    """Best-effort conversion for metadata JSON writing."""
    value = to_plain(value)
    try:
        json.dumps(value)
        return value
    except TypeError:
        if isinstance(value, dict):
            return {str(k): json_safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [json_safe(v) for v in value]
        return str(value)


def load_checkpoint_file(checkpoint_path: Path) -> Dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))
    if not isinstance(checkpoint, dict):
        raise ValueError(f"checkpoint did not load as a dictionary: {checkpoint_path}")
    return checkpoint


def extract_checkpoint_hparams(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """Return Lightning checkpoint hyperparameters as a plain dictionary."""
    for key in ("hyper_parameters", "hparams", "module_arguments"):
        value = checkpoint.get(key)
        if value is not None:
            plain = to_plain(value)
            if isinstance(plain, dict):
                return plain
    return {}


def remove_runtime_hparams(hparams: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = copy.deepcopy(hparams)
    for key in [
        "outdir",
        "node_histogram",
        "train_dataset",
        "val_dataset",
        "test_dataset",
        "training_step_outputs",
        "validation_step_outputs",
    ]:
        cleaned.pop(key, None)
    return cleaned


def merge_checkpoint_hparams_into_config(
    previous_config: Dict[str, Any], checkpoint_hparams: Dict[str, Any]
) -> Dict[str, Any]:
    config = copy.deepcopy(previous_config)
    cleaned = remove_runtime_hparams(checkpoint_hparams)
    for key, value in cleaned.items():
        config[key] = value
    return config


def to_namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return Namespace(**{key: to_namespace(val) for key, val in value.items()})
    if isinstance(value, list):
        return [to_namespace(item) for item in value]
    return value


def add_repo_imports(repo_dir: Path) -> None:
    repo_dir = repo_dir.resolve()
    if not repo_dir.exists():
        raise FileNotFoundError(f"repo_dir does not exist: {repo_dir}")
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    os.chdir(str(repo_dir))


def infer_run_name(round_dir: Optional[Path]) -> str:
    if round_dir is None:
        return "AL_finetune"
    name = round_dir.name.strip() or "round"
    return f"{name}_finetune"


def resolve_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a DiffSBDD checkpoint on an active-learning selected-pose dataset."
    )

    parser.add_argument(
        "--repo_dir",
        type=Path,
        required=True,
        help="DiffSBDD repository directory containing train.py and lightning_modules.py.",
    )
    parser.add_argument(
        "--previous_config",
        "--base_config",
        dest="previous_config",
        type=Path,
        required=True,
        help="Previous/base YAML config.",
    )
    parser.add_argument(
        "--previous_checkpoint",
        "--init_checkpoint",
        dest="previous_checkpoint",
        type=Path,
        required=True,
        help="Previous/base checkpoint.",
    )
    parser.add_argument(
        "--datadir",
        type=Path,
        required=True,
        help=(
            "Current round processed training-data directory containing train.npz, "
            "val.npz, train_smiles.npy, and size_distribution.npy. test.npz is optional."
        ),
    )
    parser.add_argument(
        "--round_dir",
        type=Path,
        default=None,
        help="Current active-learning round directory. Used for default logdir and metadata only.",
    )
    parser.add_argument(
        "--logdir",
        type=Path,
        default=None,
        help="Fine-tuning output root. Defaults to round_dir/08_finetune.",
    )
    parser.add_argument(
        "--run_name",
        default=None,
        help="Fine-tuning run name.",
    )
    parser.add_argument(
        "--selected_csv",
        type=Path,
        default=None,
        help="Optional selected_best_poses.csv path to record in summary/next-round metadata.",
    )
    parser.add_argument(
        "--size_distribution_policy",
        choices=["preserve_prior", "active_learning", "from_path"],
        default="preserve_prior",
        help=(
            "Which ligand-size/node-count distribution to use inside the fine-tuned checkpoint. "
            "preserve_prior keeps the previous checkpoint node_histogram."
        ),
    )
    parser.add_argument(
        "--size_distribution_path",
        type=Path,
        default=None,
        help="Explicit size_distribution.npy for --size_distribution_policy from_path.",
    )

    parser.add_argument("--lr", type=positive_float, default=1.0e-5)
    parser.add_argument("--n_epochs", type=positive_int, default=10)
    parser.add_argument("--batch_size", type=positive_int, default=4)
    parser.add_argument("--num_workers", type=nonnegative_int, default=None)
    parser.add_argument("--gpus", type=nonnegative_int, default=1)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument(
        "--wandb_mode",
        choices=["disabled", "offline", "online"],
        default="disabled",
    )
    parser.add_argument("--wandb_entity", default=None)
    parser.add_argument("--disable_periodic_sampling_eval", action="store_true")
    parser.add_argument("--eval_epochs", type=positive_int, default=None)
    parser.add_argument("--visualize_sample_epoch", type=positive_int, default=None)
    parser.add_argument("--visualize_chain_epoch", type=positive_int, default=None)
    parser.add_argument("--num_sanity_val_steps", type=nonnegative_int, default=0)
    parser.add_argument("--enable_progress_bar", action="store_true")
    parser.add_argument("--strict_weight_loading", action="store_true")
    parser.add_argument(
        "--ignore_checkpoint_hparams",
        action="store_true",
        help="Build the model only from --previous_config.",
    )
    parser.add_argument(
        "--resume_interrupted_checkpoint",
        type=Path,
        default=None,
        help="Optional checkpoint from the same fine-tuning run to resume optimizer/epoch state.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate inputs, write resolved config/metadata, load weights, then exit before training.",
    )

    args = parser.parse_args()

    args.repo_dir = args.repo_dir.resolve()
    args.previous_config = args.previous_config.resolve()
    args.previous_checkpoint = args.previous_checkpoint.resolve()
    args.datadir = args.datadir.resolve()
    if args.round_dir is not None:
        args.round_dir = args.round_dir.resolve()
    if args.logdir is None:
        if args.round_dir is None:
            parser.error("provide --logdir or --round_dir")
        args.logdir = args.round_dir / "08_finetune"
    args.logdir = args.logdir.resolve()
    if args.run_name is None:
        args.run_name = infer_run_name(args.round_dir)
    if args.selected_csv is not None:
        args.selected_csv = args.selected_csv.resolve()
    if args.size_distribution_path is not None:
        args.size_distribution_path = args.size_distribution_path.resolve()
    if args.resume_interrupted_checkpoint is not None:
        args.resume_interrupted_checkpoint = args.resume_interrupted_checkpoint.resolve()

    return args


def _inspect_npz(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=True) as data:
        keys = sorted(list(data.keys()))
        if "names" not in data:
            raise ValueError(f"{path} is missing key 'names'")
        n = int(len(data["names"]))
        if n <= 0:
            raise ValueError(f"{path} contains zero examples")
        expected_keys = {
            "names",
            "lig_coords",
            "lig_one_hot",
            "lig_mask",
            "pocket_coords",
            "pocket_one_hot",
            "pocket_mask",
        }
        missing_keys = sorted(expected_keys.difference(keys))
        if missing_keys:
            raise ValueError(f"{path} is missing keys: {missing_keys}")
        return {
            "path": str(path),
            "n_examples": n,
            "keys": keys,
            "lig_coords_shape": list(data["lig_coords"].shape),
            "pocket_coords_shape": list(data["pocket_coords"].shape),
            "lig_one_hot_shape": list(data["lig_one_hot"].shape),
            "pocket_one_hot_shape": list(data["pocket_one_hot"].shape),
        }


def check_required_files(datadir: Path) -> Dict[str, Any]:
    """Validate files needed by trainer.fit; test.npz is optional."""
    required = [
        "train.npz",
        "val.npz",
        "train_smiles.npy",
        "size_distribution.npy",
    ]
    missing = [name for name in required if not (datadir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "datadir is missing required fit files: "
            + ", ".join(str(datadir / name) for name in missing)
        )

    info: Dict[str, Any] = {
        "fit_requires_test_split": False,
        "test_split_optional": True,
    }
    for split in ["train", "val"]:
        info[split] = _inspect_npz(datadir / f"{split}.npz")

    test_path = datadir / "test.npz"
    if test_path.exists():
        info["test"] = _inspect_npz(test_path)
        info["test"]["used_by_this_wrapper"] = False
    else:
        info["test"] = {
            "path": "",
            "present": False,
            "used_by_this_wrapper": False,
        }

    size_distribution = np.load(datadir / "size_distribution.npy", allow_pickle=True)
    train_smiles = np.load(datadir / "train_smiles.npy", allow_pickle=True)
    info["size_distribution"] = {
        "path": str(datadir / "size_distribution.npy"),
        "shape": list(size_distribution.shape),
        "nonzero_bins": int(np.count_nonzero(size_distribution)),
    }
    info["train_smiles"] = {
        "path": str(datadir / "train_smiles.npy"),
        "n_smiles": int(len(train_smiles)),
    }
    return info


def load_size_distribution_array(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"size distribution file does not exist: {path}")
    arr = np.asarray(np.load(path, allow_pickle=True), dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"size distribution must be a 2D array, got shape {arr.shape} from {path}")
    if arr.size == 0 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"size distribution is empty: {path}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"size distribution contains non-finite values: {path}")
    if float(np.sum(arr)) <= 0:
        raise ValueError(f"size distribution has zero total mass: {path}")
    return arr


def node_histogram_from_checkpoint_hparams(checkpoint_hparams: Dict[str, Any]) -> Optional[np.ndarray]:
    hist = checkpoint_hparams.get("node_histogram")
    if hist is None:
        return None
    try:
        arr = np.asarray(to_plain(hist), dtype=np.float32)
    except Exception:
        return None
    if arr.ndim != 2 or arr.size == 0 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return None
    if not np.all(np.isfinite(arr)) or float(np.sum(arr)) <= 0:
        return None
    return arr


def select_node_histogram(
    args: argparse.Namespace,
    checkpoint_hparams: Dict[str, Any],
) -> Tuple[list, Dict[str, Any]]:
    policy = args.size_distribution_policy

    if policy == "preserve_prior":
        arr = node_histogram_from_checkpoint_hparams(checkpoint_hparams)
        if arr is None:
            raise ValueError(
                "--size_distribution_policy preserve_prior was requested, but the previous checkpoint "
                "does not contain a usable node_histogram in its hyperparameters."
            )
        source = "previous_checkpoint_hyper_parameters.node_histogram"
        path = ""

    elif policy == "active_learning":
        path_obj = args.datadir / "size_distribution.npy"
        arr = load_size_distribution_array(path_obj)
        source = "active_learning_datadir_size_distribution"
        path = str(path_obj)

    elif policy == "from_path":
        if args.size_distribution_path is None:
            raise ValueError("--size_distribution_policy from_path requires --size_distribution_path")
        arr = load_size_distribution_array(args.size_distribution_path)
        source = "explicit_size_distribution_path"
        path = str(args.size_distribution_path)

    else:
        raise ValueError(f"Unknown size_distribution_policy: {policy}")

    info = {
        "policy": policy,
        "source": source,
        "path": path,
        "shape": list(arr.shape),
        "nonzero_bins": int(np.count_nonzero(arr)),
        "total_mass": float(np.sum(arr)),
    }
    return arr.astype(np.float32).tolist(), info


def build_resolved_config(
    args: argparse.Namespace,
    previous_config: Dict[str, Any],
    checkpoint_hparams: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if checkpoint_hparams and not args.ignore_checkpoint_hparams:
        config = merge_checkpoint_hparams_into_config(previous_config, checkpoint_hparams)
        config["architecture_source"] = "previous_checkpoint_hyper_parameters"
    else:
        config = copy.deepcopy(previous_config)
        config["architecture_source"] = "previous_config_yaml"

    config["run_name"] = args.run_name
    config["logdir"] = str(args.logdir)
    config["datadir"] = str(args.datadir)
    config["size_distribution_policy"] = str(args.size_distribution_policy)
    config["size_distribution_path"] = str(args.size_distribution_path) if args.size_distribution_path else ""
    config["lr"] = float(args.lr)
    config["n_epochs"] = int(args.n_epochs)
    config["batch_size"] = int(args.batch_size)
    config["gpus"] = int(args.gpus)
    config["num_sanity_val_steps"] = int(args.num_sanity_val_steps)
    config["enable_progress_bar"] = bool(args.enable_progress_bar)

    if args.num_workers is not None:
        config["num_workers"] = int(args.num_workers)
    else:
        config.setdefault("num_workers", 0)

    config.setdefault("virtual_nodes", False)
    config.setdefault("augment_noise", 0)
    config.setdefault("augment_rotation", False)
    config.setdefault("clip_grad", True)
    config.setdefault("auxiliary_loss", False)
    config.setdefault("loss_params", {"max_weight": 0.001, "schedule": "linear", "clamp_lj": 3.0})
    config.setdefault("accumulate_grad_batches", 1)

    wandb_params = dict(config.get("wandb_params") or {})
    wandb_params["mode"] = args.wandb_mode
    if args.wandb_entity is not None:
        wandb_params["entity"] = args.wandb_entity
    else:
        wandb_params.setdefault("entity", None)
    wandb_params.setdefault("group", "active_learning")
    config["wandb_params"] = wandb_params

    eval_params = dict(config.get("eval_params") or {})
    eval_params["smiles_file"] = str(args.datadir / "train_smiles.npy")
    eval_params.setdefault("n_eval_samples", 100)
    eval_params.setdefault("eval_batch_size", min(100, args.batch_size))
    eval_params.setdefault("n_visualize_samples", min(5, args.batch_size))
    eval_params.setdefault("keep_frames", 100)
    config["eval_params"] = eval_params

    if args.disable_periodic_sampling_eval:
        large_interval = int(args.n_epochs) + 10**6
        config["eval_epochs"] = large_interval
        config["visualize_sample_epoch"] = large_interval
        config["visualize_chain_epoch"] = large_interval
    else:
        if args.eval_epochs is not None:
            config["eval_epochs"] = int(args.eval_epochs)
        else:
            config.setdefault("eval_epochs", 50)
        if args.visualize_sample_epoch is not None:
            config["visualize_sample_epoch"] = int(args.visualize_sample_epoch)
        else:
            config.setdefault("visualize_sample_epoch", 50)
        if args.visualize_chain_epoch is not None:
            config["visualize_chain_epoch"] = int(args.visualize_chain_epoch)
        else:
            config.setdefault("visualize_chain_epoch", 50)

    required_model_keys = ["dataset", "egnn_params", "diffusion_params", "mode"]
    missing = [key for key in required_model_keys if key not in config]
    if missing:
        raise KeyError(
            "Resolved config is missing required model keys: " + ", ".join(missing)
        )

    return config


def instantiate_model(config: Dict[str, Any], out_dir: Path, node_histogram: list):
    from lightning_modules import LigandPocketDDPM

    return LigandPocketDDPM(
        outdir=out_dir,
        dataset=config["dataset"],
        datadir=config["datadir"],
        batch_size=config["batch_size"],
        lr=config["lr"],
        egnn_params=to_namespace(config["egnn_params"]),
        diffusion_params=to_namespace(config["diffusion_params"]),
        num_workers=config.get("num_workers", 0),
        augment_noise=config.get("augment_noise", 0),
        augment_rotation=config.get("augment_rotation", False),
        clip_grad=config.get("clip_grad", True),
        eval_epochs=config.get("eval_epochs", 50),
        eval_params=to_namespace(config["eval_params"]),
        visualize_sample_epoch=config.get("visualize_sample_epoch", 50),
        visualize_chain_epoch=config.get("visualize_chain_epoch", 50),
        auxiliary_loss=config.get("auxiliary_loss", False),
        loss_params=to_namespace(config.get("loss_params", {})),
        mode=config["mode"],
        node_histogram=node_histogram,
        pocket_representation=config.get("pocket_representation", "CA"),
        virtual_nodes=config.get("virtual_nodes", False),
    )


def load_weight_initialization(
    model, checkpoint_path: Path, strict: bool, checkpoint: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    if checkpoint is None:
        checkpoint = load_checkpoint_file(checkpoint_path)
    if "state_dict" not in checkpoint:
        raise KeyError(f"checkpoint does not contain state_dict: {checkpoint_path}")
    try:
        result = model.load_state_dict(checkpoint["state_dict"], strict=strict)
    except RuntimeError as exc:
        message = str(exc)
        if "size mismatch" in message:
            raise RuntimeError(
                "Checkpoint weights do not match the instantiated model architecture. "
                "This usually means the YAML config does not match the checkpoint. "
                "Use the default behavior, which reads architecture hyperparameters from "
                "the checkpoint, and do not pass --ignore_checkpoint_hparams. Original error:\n"
                + message
            ) from exc
        raise
    return {
        "checkpoint": str(checkpoint_path),
        "strict": bool(strict),
        "missing_keys": list(getattr(result, "missing_keys", [])),
        "unexpected_keys": list(getattr(result, "unexpected_keys", [])),
        "checkpoint_epoch": checkpoint.get("epoch", None),
        "checkpoint_global_step": checkpoint.get("global_step", None),
    }


def scalar_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        value = value.detach().cpu().item()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    return None


def load_existing_loss_history(path: Path) -> Dict[int, Dict[str, Any]]:
    records: Dict[int, Dict[str, Any]] = {}
    if not path.exists() or path.stat().st_size == 0:
        return records

    try:
        with path.open("r", newline="") as handle:
            for row in csv.DictReader(handle):
                raw_epoch = str(row.get("epoch", "")).strip()
                if raw_epoch == "":
                    continue
                try:
                    epoch = int(float(raw_epoch))
                except ValueError:
                    continue
                clean: Dict[str, Any] = {"epoch": epoch}
                for key, raw_value in row.items():
                    if key is None or key == "epoch":
                        continue
                    value = str(raw_value or "").strip()
                    if value == "":
                        continue
                    try:
                        clean[key] = float(value)
                    except ValueError:
                        clean[key] = value
                records[epoch] = clean
    except Exception as exc:
        print(f"WARNING: could not read existing loss history {path}: {exc}")
    return records


def ordered_loss_columns(records: Dict[int, Dict[str, Any]]) -> List[str]:
    all_columns = set()
    for row in records.values():
        all_columns.update(row.keys())

    preferred = [
        "epoch",
        "global_step",
        "learning_rate",
        "loss/train",
        "loss/val",
        "error_t_lig/train",
        "error_t_lig/val",
        "error_t_pocket/train",
        "error_t_pocket/val",
        "loss_0/train",
        "loss_0/val",
        "kl_prior/train",
        "kl_prior/val",
    ]
    columns = [name for name in preferred if name in all_columns]
    columns.extend(sorted(all_columns.difference(columns)))
    return columns


def write_loss_history_csv(path: Path, records: Dict[int, Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ordered_loss_columns(records)
    if not columns:
        columns = ["epoch"]

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for epoch in sorted(records):
            row = records[epoch]
            writer.writerow({key: row.get(key, "") for key in columns})
    tmp_path.replace(path)


def make_loss_history_callback(out_dir: Path):
    import pytorch_lightning as pl

    class LossHistoryCallback(pl.Callback):
        def __init__(self, history_path: Path):
            super().__init__()
            self.history_path = Path(history_path)
            self.records = load_existing_loss_history(self.history_path)
            self.train_weighted_sums: Dict[str, float] = {}
            self.train_weight_sums: Dict[str, float] = {}

        def on_train_epoch_start(self, trainer, pl_module) -> None:
            self.train_weighted_sums = {}
            self.train_weight_sums = {}

        @staticmethod
        def _batch_weight(batch: Any) -> float:
            if isinstance(batch, dict):
                values = batch.get("num_lig_atoms")
                if values is not None:
                    try:
                        return float(len(values))
                    except TypeError:
                        pass
            return 1.0

        def on_train_batch_end(
            self,
            trainer,
            pl_module,
            outputs,
            batch,
            batch_idx,
            unused: int = 0,
        ) -> None:
            if not isinstance(outputs, dict):
                return

            weight = self._batch_weight(batch)
            for metric_name, raw_value in outputs.items():
                value = scalar_float(raw_value)
                if value is None:
                    continue
                key = str(metric_name)
                if not key.endswith("/train"):
                    key = f"{key}/train"
                self.train_weighted_sums[key] = (
                    self.train_weighted_sums.get(key, 0.0) + value * weight
                )
                self.train_weight_sums[key] = (
                    self.train_weight_sums.get(key, 0.0) + weight
                )

        @staticmethod
        def _learning_rate(trainer) -> Optional[float]:
            try:
                optimizers = trainer.optimizers
                if not optimizers:
                    return None
                groups = optimizers[0].param_groups
                if not groups:
                    return None
                return float(groups[0]["lr"])
            except Exception:
                return None

        def _record_common(self, trainer) -> Dict[str, Any]:
            epoch = int(trainer.current_epoch)
            row = self.records.setdefault(epoch, {"epoch": epoch})
            row["epoch"] = epoch
            row["global_step"] = int(trainer.global_step)
            lr = self._learning_rate(trainer)
            if lr is not None:
                row["learning_rate"] = lr
            return row

        def _write(self, trainer) -> None:
            if bool(getattr(trainer, "is_global_zero", True)):
                write_loss_history_csv(self.history_path, self.records)

        def on_train_epoch_end(self, trainer, pl_module) -> None:
            row = self._record_common(trainer)
            for key, weighted_sum in self.train_weighted_sums.items():
                denominator = self.train_weight_sums.get(key, 0.0)
                if denominator > 0:
                    row[key] = weighted_sum / denominator
            self._write(trainer)

        def on_validation_epoch_end(self, trainer, pl_module) -> None:
            if bool(getattr(trainer, "sanity_checking", False)):
                return

            row = self._record_common(trainer)
            metric_sources = [
                getattr(trainer, "callback_metrics", {}),
                getattr(trainer, "logged_metrics", {}),
            ]
            for metrics in metric_sources:
                for raw_name, raw_value in dict(metrics).items():
                    name = str(raw_name)
                    value = scalar_float(raw_value)
                    if value is None:
                        continue
                    if name.endswith("/val") or name.startswith("val/"):
                        row[name] = value
            self._write(trainer)

        def on_fit_end(self, trainer, pl_module) -> None:
            self._write(trainer)

    return LossHistoryCallback(out_dir / "training_loss_history.csv")


def make_trainer(
    args: argparse.Namespace,
    config: Dict[str, Any],
    out_dir: Path,
) -> Tuple[Any, Dict[str, str]]:
    import pytorch_lightning as pl

    csv_logger = pl.loggers.CSVLogger(
        save_dir=str(out_dir),
        name="lightning_csv",
        version="version_0",
    )

    wandb_params = to_namespace(config["wandb_params"])
    wandb_mode = str(getattr(wandb_params, "mode", "disabled"))
    loggers = [csv_logger]
    if wandb_mode != "disabled":
        wandb_logger = pl.loggers.WandbLogger(
            save_dir=str(config["logdir"]),
            project="ligand-pocket-ddpm",
            group=getattr(wandb_params, "group", "active_learning"),
            name=config["run_name"],
            id=config["run_name"],
            resume=False,
            entity=getattr(wandb_params, "entity", None),
            mode=wandb_mode,
        )
        loggers.append(wandb_logger)

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        dirpath=Path(out_dir, "checkpoints"),
        filename="best-model-epoch={epoch:02d}",
        monitor="loss/val",
        save_top_k=1,
        save_last=True,
        mode="min",
    )
    loss_history_callback = make_loss_history_callback(out_dir)

    trainer_kwargs = dict(
        max_epochs=int(config["n_epochs"]),
        logger=loggers,
        callbacks=[checkpoint_callback, loss_history_callback],
        enable_progress_bar=bool(config.get("enable_progress_bar", False)),
        num_sanity_val_steps=int(config.get("num_sanity_val_steps", 0)),
        accumulate_grad_batches=int(config.get("accumulate_grad_batches", 1)),
    )

    if int(args.gpus) > 0:
        trainer_kwargs.update(
            accelerator="gpu",
            devices=int(args.gpus),
            strategy=("ddp" if int(args.gpus) > 1 else None),
        )
    else:
        trainer_kwargs.update(accelerator="cpu", devices=1)

    trainer = pl.Trainer(**trainer_kwargs)
    logging_paths = {
        "epoch_loss_history": str(out_dir / "training_loss_history.csv"),
        "raw_lightning_metrics": str(Path(csv_logger.log_dir) / "metrics.csv"),
        "csv_logger_directory": str(csv_logger.log_dir),
    }
    return trainer, logging_paths


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("w") as handle:
        json.dump(json_safe(payload), handle, indent=2)


def main() -> None:
    args = resolve_args()

    if not args.previous_config.exists():
        raise FileNotFoundError(f"previous_config does not exist: {args.previous_config}")
    if not args.previous_checkpoint.exists():
        raise FileNotFoundError(f"previous_checkpoint does not exist: {args.previous_checkpoint}")
    if args.resume_interrupted_checkpoint is not None and not args.resume_interrupted_checkpoint.exists():
        raise FileNotFoundError(
            f"resume_interrupted_checkpoint does not exist: {args.resume_interrupted_checkpoint}"
        )

    data_info = check_required_files(args.datadir)

    add_repo_imports(args.repo_dir)

    try:
        import pytorch_lightning as pl
    except ImportError as exc:
        raise SystemExit("pytorch_lightning is required in the DiffSBDD environment.") from exc

    pl.seed_everything(args.random_seed, workers=True)

    previous_config = load_yaml(args.previous_config)
    previous_checkpoint = load_checkpoint_file(args.previous_checkpoint)
    checkpoint_hparams = extract_checkpoint_hparams(previous_checkpoint)
    resolved_config = build_resolved_config(args, previous_config, checkpoint_hparams)
    node_histogram, size_distribution_info = select_node_histogram(args, checkpoint_hparams)

    out_dir = Path(resolved_config["logdir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    resolved_config_path = out_dir / "finetune_config_resolved.yml"
    previous_config_copy_path = out_dir / "previous_config_input.yml"
    command_log_path = out_dir / "finetune_command_log.json"
    summary_path = out_dir / "finetune_summary.json"
    next_inputs_path = out_dir / "next_round_inputs.json"
    loss_history_path = out_dir / "training_loss_history.csv"

    save_yaml(resolved_config_path, resolved_config)
    shutil.copyfile(args.previous_config, previous_config_copy_path)

    command_payload = {
        "argv": sys.argv,
        "repo_dir": str(args.repo_dir),
        "previous_config": str(args.previous_config),
        "previous_checkpoint": str(args.previous_checkpoint),
        "datadir": str(args.datadir),
        "round_dir": str(args.round_dir) if args.round_dir else "",
        "selected_csv": str(args.selected_csv) if args.selected_csv else "",
        "resolved_config": str(resolved_config_path),
        "out_dir": str(out_dir),
        "active_learning_mode": "weight_initialization_only",
        "training_execution": "trainer.fit_only",
        "test_split_required": False,
        "test_split_present": bool((args.datadir / "test.npz").is_file()),
        "resume_interrupted_checkpoint": str(args.resume_interrupted_checkpoint) if args.resume_interrupted_checkpoint else "",
        "dry_run": bool(args.dry_run),
        "ignore_checkpoint_hparams": bool(args.ignore_checkpoint_hparams),
        "checkpoint_hparams_found": bool(checkpoint_hparams),
        "architecture_source": resolved_config.get("architecture_source", ""),
        "size_distribution_policy": args.size_distribution_policy,
        "size_distribution_path": str(args.size_distribution_path) if args.size_distribution_path else "",
    }
    write_json(command_log_path, command_payload)

    model = instantiate_model(resolved_config, out_dir, node_histogram=node_histogram)

    weight_load_info: Dict[str, Any]
    ckpt_path_for_trainer: Optional[str] = None
    if args.resume_interrupted_checkpoint is None:
        weight_load_info = load_weight_initialization(
            model=model,
            checkpoint_path=args.previous_checkpoint,
            strict=bool(args.strict_weight_loading),
            checkpoint=previous_checkpoint,
        )
    else:
        weight_load_info = {
            "checkpoint": str(args.resume_interrupted_checkpoint),
            "mode": "interrupted_run_resume_via_trainer_ckpt_path",
            "previous_checkpoint_argument_recorded_but_not_loaded_now": str(args.previous_checkpoint),
        }
        ckpt_path_for_trainer = str(args.resume_interrupted_checkpoint)

    summary_payload = {
        "status": "dry_run_complete" if args.dry_run else "initialized",
        "out_dir": str(out_dir),
        "resolved_config": str(resolved_config_path),
        "previous_config": str(args.previous_config),
        "previous_checkpoint": str(args.previous_checkpoint),
        "datadir": str(args.datadir),
        "data_info": data_info,
        "training_execution": {
            "method": "trainer.fit",
            "trainer_test_called": False,
            "test_split_required": False,
        },
        "size_distribution_info": size_distribution_info,
        "weight_load_info": weight_load_info,
        "architecture_info": {
            "source": resolved_config.get("architecture_source", ""),
            "checkpoint_hparams_found": bool(checkpoint_hparams),
            "checkpoint_hparam_keys": sorted(list(checkpoint_hparams.keys())),
        },
        "training_settings": {
            "lr": resolved_config["lr"],
            "n_epochs": resolved_config["n_epochs"],
            "batch_size": resolved_config["batch_size"],
            "gpus": resolved_config["gpus"],
            "wandb_mode": resolved_config["wandb_params"].get("mode"),
            "size_distribution_policy": args.size_distribution_policy,
        },
        "metric_logging": {
            "epoch_loss_history": str(loss_history_path),
            "raw_lightning_metrics": "created when training starts",
            "wandb_mode": resolved_config["wandb_params"].get("mode"),
        },
    }

    if args.dry_run:
        write_json(summary_path, summary_payload)
        write_json(
            next_inputs_path,
            {
                "dry_run": True,
                "checkpoint_for_next_sampling": "",
                "checkpoint_for_next_finetuning": "",
                "config_for_next_finetuning": str(resolved_config_path),
                "training_data_used": str(args.datadir),
                "size_distribution_policy": args.size_distribution_policy,
                "size_distribution_info": size_distribution_info,
                "selected_csv_used": str(args.selected_csv) if args.selected_csv else "",
                "parent_checkpoint": str(args.previous_checkpoint),
                "parent_config": str(args.previous_config),
            },
        )
        print("Dry run complete.")
        print(f"Resolved config: {resolved_config_path}")
        print(f"Summary: {summary_path}")
        return

    trainer, logging_paths = make_trainer(args, resolved_config, out_dir)
    summary_payload["metric_logging"] = logging_paths
    write_json(summary_path, summary_payload)

    # Fit-only workflow: no trainer.test call and no test.npz dependency.
    trainer.fit(model=model, ckpt_path=ckpt_path_for_trainer)

    last_ckpt = out_dir / "checkpoints" / "last.ckpt"
    best_model_path = ""
    for callback in trainer.callbacks:
        if callback.__class__.__name__ == "ModelCheckpoint":
            best_model_path = str(getattr(callback, "best_model_path", ""))
            break

    summary_payload["status"] = "training_complete"
    summary_payload["last_checkpoint"] = str(last_ckpt)
    summary_payload["best_model_checkpoint"] = best_model_path
    summary_payload["metric_logging"] = logging_paths

    loss_records = load_existing_loss_history(loss_history_path)
    if loss_records:
        epochs = sorted(loss_records)
        final_row = loss_records[epochs[-1]]
        val_rows = [
            row for _, row in sorted(loss_records.items())
            if scalar_float(row.get("loss/val")) is not None
        ]
        best_val_row = (
            min(val_rows, key=lambda row: float(row["loss/val"]))
            if val_rows else None
        )
        summary_payload["loss_history_summary"] = {
            "n_recorded_epochs": len(loss_records),
            "first_epoch": epochs[0],
            "last_epoch": epochs[-1],
            "final_epoch_metrics": final_row,
            "best_validation_epoch": (
                int(best_val_row["epoch"]) if best_val_row is not None else None
            ),
            "best_validation_loss": (
                float(best_val_row["loss/val"]) if best_val_row is not None else None
            ),
        }
    else:
        summary_payload["loss_history_summary"] = {
            "n_recorded_epochs": 0,
            "warning": "No epoch metrics were captured.",
        }
    write_json(summary_path, summary_payload)

    next_payload = {
        "dry_run": False,
        "checkpoint_for_next_sampling": str(last_ckpt),
        "checkpoint_for_next_finetuning": str(last_ckpt),
        "best_checkpoint_optional": best_model_path,
        "config_for_next_finetuning": str(resolved_config_path),
        "training_data_used": str(args.datadir),
        "size_distribution_policy": args.size_distribution_policy,
        "size_distribution_info": size_distribution_info,
        "selected_csv_used": str(args.selected_csv) if args.selected_csv else "",
        "parent_checkpoint": str(args.previous_checkpoint),
        "parent_config": str(args.previous_config),
        "round_dir": str(args.round_dir) if args.round_dir else "",
        "run_dir": str(out_dir),
        "epoch_loss_history": logging_paths["epoch_loss_history"],
        "raw_lightning_metrics": logging_paths["raw_lightning_metrics"],
        "test_split_required": False,
    }
    write_json(next_inputs_path, next_payload)

    print("Fine-tuning complete.")
    print(f"Run directory: {out_dir}")
    print(f"Last checkpoint: {last_ckpt}")
    print(f"Size distribution policy: {args.size_distribution_policy} ({size_distribution_info['source']})")
    if best_model_path:
        print(f"Best checkpoint: {best_model_path}")
    print(f"Resolved config for next fine-tuning round: {resolved_config_path}")
    print(f"Epoch-level loss history: {logging_paths['epoch_loss_history']}")
    print(f"Raw Lightning metrics: {logging_paths['raw_lightning_metrics']}")
    print(f"Next-round pointer file: {next_inputs_path}")


if __name__ == "__main__":
    main()