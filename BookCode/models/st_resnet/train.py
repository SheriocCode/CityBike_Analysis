from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from common.data import HISTORY_HOURS
from models.st_resnet.dataset import CitiBikeSTResNetDataset
from models.st_resnet.networks import STResNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ST-ResNet directly on CitiBike grid data.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--history-hours", type=int, default=HISTORY_HOURS)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--residual-units", type=int, default=8)
    parser.add_argument("--output-activation", choices=["none", "sigmoid", "softplus"], default="none")
    parser.add_argument("--selection-metric", choices=["rmse", "nonzero_rmse"], default="nonzero_rmse")
    parser.add_argument(
        "--positive-weight",
        type=float,
        default=8.0,
        help="Extra loss weight for cells with positive target flow. Set 0 for plain MSE.",
    )
    parser.add_argument("--train-hours", type=int, default=72 * 24)
    parser.add_argument("--validate-hours", type=int, default=20 * 24)
    parser.add_argument("--test-hours", type=int, default=20 * 24)
    parser.add_argument("--years", type=str, default="2015", help="Years to load, e.g. 2015 or 2013-2017.")
    parser.add_argument("--seed", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints")
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Load best checkpoint, write validation channel calibration, and exit.",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: STResNet,
    loader: DataLoader,
    device: torch.device,
    optimizer: optim.Optimizer | None = None,
    positive_weight: float = 0.0,
) -> dict:
    is_train = optimizer is not None
    model.train(is_train)
    mse_sum = 0.0
    mae_sum = 0.0
    nonzero_mse_sum = 0.0
    nonzero_mae_sum = 0.0
    sample_count = 0
    value_count = 0
    nonzero_count = 0
    pred_sum = 0.0
    target_sum = 0.0

    for x, y in loader:
        x = x.float().to(device)
        y = y.float().to(device)
        if is_train:
            optimizer.zero_grad()

        pred = model(x)
        sq_error = (pred - y) ** 2
        abs_error = torch.abs(pred - y)
        if is_train and positive_weight > 0:
            weights = 1.0 + positive_weight * (y > 0).float()
            loss = torch.mean(sq_error * weights)
        else:
            loss = torch.mean(sq_error)
        if is_train:
            loss.backward()
            optimizer.step()

        batch_size = x.size(0)
        values = y.numel()
        nonzero_mask = y > 0
        nonzero_values = int(nonzero_mask.sum().item())
        mse_sum += float(sq_error.sum().item())
        mae_sum += float(abs_error.sum().item())
        if nonzero_values:
            nonzero_mse_sum += float(sq_error[nonzero_mask].sum().item())
            nonzero_mae_sum += float(abs_error[nonzero_mask].sum().item())
        sample_count += batch_size
        value_count += values
        nonzero_count += nonzero_values
        pred_sum += float(torch.clamp(pred, min=0).sum().item())
        target_sum += float(y.sum().item())

    mean_mse = mse_sum / max(value_count, 1)
    mean_mae = mae_sum / max(value_count, 1)
    nonzero_mse = nonzero_mse_sum / max(nonzero_count, 1)
    nonzero_mae = nonzero_mae_sum / max(nonzero_count, 1)
    return {
        "rmse": float(np.sqrt(mean_mse)),
        "mae": float(mean_mae),
        "nonzero_rmse": float(np.sqrt(nonzero_mse)),
        "nonzero_mae": float(nonzero_mae),
        "pred_sum": pred_sum,
        "target_sum": target_sum,
        "nonzero_ratio": nonzero_count / max(value_count, 1),
        "samples": sample_count,
    }


def zero_baseline(loader: DataLoader) -> dict:
    mse_sum = 0.0
    mae_sum = 0.0
    value_count = 0
    target_sum = 0.0
    for _, y in loader:
        sq_error = y**2
        abs_error = torch.abs(y)
        mse_sum += float(sq_error.sum().item())
        mae_sum += float(abs_error.sum().item())
        value_count += y.numel()
        target_sum += float(y.sum().item())
    return {
        "rmse": float(np.sqrt(mse_sum / max(value_count, 1))),
        "mae": float(mae_sum / max(value_count, 1)),
        "target_sum": target_sum,
    }


def channel_calibration(model: STResNet, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    pred_sum = torch.zeros(2, device=device)
    target_sum = torch.zeros(2, device=device)
    sq_error_before = 0.0
    sq_error_after = 0.0
    value_count = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.float().to(device)
            y = y.float().to(device)
            pred = torch.clamp(model(x), min=0)
            pred_sum += pred.sum(dim=(0, 2, 3))
            target_sum += y.sum(dim=(0, 2, 3))
            sq_error_before += float(((pred - y) ** 2).sum().item())
            value_count += y.numel()

        scale = target_sum / torch.clamp(pred_sum, min=1e-8)

        for x, y in loader:
            x = x.float().to(device)
            y = y.float().to(device)
            pred = torch.clamp(model(x), min=0)
            pred = pred * scale.view(1, -1, 1, 1)
            sq_error_after += float(((pred - y) ** 2).sum().item())

    return {
        "enabled": True,
        "method": "validation_channel_total_scale",
        "scale": [float(v) for v in scale.detach().cpu().tolist()],
        "pred_sum_before": [float(v) for v in pred_sum.detach().cpu().tolist()],
        "target_sum": [float(v) for v in target_sum.detach().cpu().tolist()],
        "rmse_before": float(np.sqrt(sq_error_before / max(value_count, 1))),
        "rmse_after": float(np.sqrt(sq_error_after / max(value_count, 1))),
    }


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_checkpoint = args.checkpoint_dir / "best_st_resnet.pt"
    if args.calibrate_only and best_checkpoint.exists():
        checkpoint_meta = torch.load(best_checkpoint, map_location="cpu")
        args.years = checkpoint_meta.get("years", args.years)

    split = (args.train_hours, args.validate_hours, args.test_hours)

    train_dataset = CitiBikeSTResNetDataset(BASE_DIR, "train", split, args.history_hours, years=args.years)
    validate_dataset = CitiBikeSTResNetDataset(BASE_DIR, "validate", split, args.history_hours, years=args.years)
    test_dataset = CitiBikeSTResNetDataset(BASE_DIR, "test", split, args.history_hours, years=args.years)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    validate_loader = DataLoader(
        validate_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = STResNet(
        in_channels=args.history_hours * 2,
        hidden_channels=args.hidden_channels,
        num_residual_units=args.residual_units,
        output_activation=args.output_activation,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.checkpoint_dir / "training_history.json"
    best_validate_score = float("inf")
    history = []

    print(f"device: {device}")
    print(f"train/validate/test samples: {len(train_dataset)}/{len(validate_dataset)}/{len(test_dataset)}")
    val_zero = zero_baseline(validate_loader)
    print(f"validate zero baseline: rmse={val_zero['rmse']:.6f} mae={val_zero['mae']:.6f}")

    if args.calibrate_only:
        checkpoint = torch.load(best_checkpoint, map_location=device)
        checkpoint_model = STResNet(
            in_channels=int(checkpoint.get("history_hours", args.history_hours)) * 2,
            hidden_channels=int(checkpoint.get("hidden_channels", args.hidden_channels)),
            num_residual_units=int(checkpoint.get("residual_units", args.residual_units)),
            output_activation=str(checkpoint.get("output_activation", args.output_activation)),
        ).to(device)
        checkpoint_model.load_state_dict(checkpoint["model_state_dict"])
        calibration = channel_calibration(checkpoint_model, validate_loader, device)
        checkpoint["output_calibration"] = calibration
        torch.save(checkpoint, best_checkpoint)
        print(
            "validation calibration: "
            f"scale={calibration['scale']} "
            f"rmse_before={calibration['rmse_before']:.6f} "
            f"rmse_after={calibration['rmse_after']:.6f}"
        )
        print(f"Updated checkpoint: {best_checkpoint}")
        return

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = run_epoch(model, train_loader, device, optimizer, args.positive_weight)
        with torch.no_grad():
            validate_metrics = run_epoch(model, validate_loader, device)
        train_rmse = train_metrics["rmse"]
        train_mae = train_metrics["mae"]
        validate_rmse = validate_metrics["rmse"]
        validate_mae = validate_metrics["mae"]
        validate_score = validate_metrics[args.selection_metric]
        scheduler.step(validate_score)

        row = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validate_{key}": value for key, value in validate_metrics.items()},
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.time() - t0, 3),
        }
        history.append(row)

        if validate_score < best_validate_score:
            best_validate_score = validate_score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": "ST-ResNet",
                    "history_hours": args.history_hours,
                    "years": args.years,
                    "hidden_channels": args.hidden_channels,
                    "residual_units": args.residual_units,
                    "output_activation": args.output_activation,
                    "selection_metric": args.selection_metric,
                    "best_validate_score": best_validate_score,
                    "best_validate_rmse": validate_rmse,
                    "best_validate_nonzero_rmse": validate_metrics["nonzero_rmse"],
                    "args": vars(args) | {"checkpoint_dir": str(args.checkpoint_dir)},
                },
                best_checkpoint,
            )

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"train_rmse={train_rmse:.6f} train_mae={train_mae:.6f} "
            f"val_rmse={validate_rmse:.6f} val_mae={validate_mae:.6f} "
            f"val_nonzero_rmse={validate_metrics['nonzero_rmse']:.6f} "
            f"val_pred_sum={validate_metrics['pred_sum']:.2f} val_target_sum={validate_metrics['target_sum']:.2f} "
            f"best_{args.selection_metric}={best_validate_score:.6f} "
            f"cost={(time.time() - t0) / 60:.2f}min"
        )

    checkpoint = torch.load(best_checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    calibration = channel_calibration(model, validate_loader, device)
    checkpoint["output_calibration"] = calibration
    torch.save(checkpoint, best_checkpoint)
    print(
        "validation calibration: "
        f"scale={calibration['scale']} "
        f"rmse_before={calibration['rmse_before']:.6f} "
        f"rmse_after={calibration['rmse_after']:.6f}"
    )
    with torch.no_grad():
        test_metrics = run_epoch(model, test_loader, device)

    summary = {
        "selection_metric": args.selection_metric,
        "best_validate_score": best_validate_score,
        **{f"test_{key}": value for key, value in test_metrics.items()},
        "checkpoint": str(best_checkpoint),
        "output_calibration": calibration,
        "history": history,
    }
    history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved best checkpoint: {best_checkpoint}")
    print(f"Test RMSE={test_metrics['rmse']:.6f}, Test MAE={test_metrics['mae']:.6f}")


if __name__ == "__main__":
    main()
