from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from models.transfer_mmd.data_loaders import CitiBikeDataset, NYCTaxiDataset
from models.transfer_mmd.losses import DAN
from models.transfer_mmd.networks import MMDNet, PredictNet, SharedNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Transfer-MMD on NYCTaxi source and CitiBike target data.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--train-hours", type=int, default=72 * 24)
    parser.add_argument("--validate-hours", type=int, default=20 * 24)
    parser.add_argument("--test-hours", type=int, default=20 * 24)
    parser.add_argument("--target-samples", type=int, default=64)
    parser.add_argument("--mmd-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=32)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints")
    parser.add_argument("--log-dir", type=Path, default=Path(__file__).resolve().parent / "logs")
    return parser.parse_args()


def seed_everything(seed: int, device: torch.device) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed, device)
    split = [args.train_hours, args.validate_hours, args.test_hours]

    src_train_dataset = NYCTaxiDataset(mode="train", split=split, base_dir=BASE_DIR)
    tgt_train_dataset = CitiBikeDataset(
        mode="train",
        split=split,
        base_dir=BASE_DIR,
        sampled_train_size=args.target_samples,
        seed=0,
    )
    tgt_validate_dataset = CitiBikeDataset(mode="validate", split=split, base_dir=BASE_DIR)

    src_train_dataloader = DataLoader(src_train_dataset, batch_size=args.batch_size, shuffle=True)
    tgt_train_dataloader = DataLoader(tgt_train_dataset, batch_size=args.batch_size, shuffle=False)
    tgt_validate_dataloader = DataLoader(tgt_validate_dataset, batch_size=args.batch_size, shuffle=False)

    base_net = SharedNet().to(device)
    transfer_net = MMDNet().to(device)
    task_net = PredictNet().to(device)
    for param in base_net.parameters():
        param.requires_grad = False

    optimizer = optim.Adam(
        [
            {"params": base_net.parameters()},
            {"params": transfer_net.parameters()},
            {"params": task_net.parameters()},
        ],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    task_criterion = nn.MSELoss()

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    best_rmse = float("inf")
    history = []

    print(f"device: {device}")
    print(f"source train batches: {len(src_train_dataloader)}")
    print(f"target train/validate batches: {len(tgt_train_dataloader)}/{len(tgt_validate_dataloader)}")

    for epoch in range(args.epochs):
        t0 = time.time()
        base_net.train()
        transfer_net.train()
        task_net.train()

        src_train_average_rmse = 0.0
        mmd_loss_average = 0.0
        iter_src = iter(src_train_dataloader)
        iter_tgt = iter(tgt_train_dataloader)

        for index in range(len(src_train_dataloader)):
            src_data_x, src_data_y = next(iter_src)
            tgt_data_x, _ = next(iter_tgt)
            if (index + 1) % len(tgt_train_dataloader) == 0:
                iter_tgt = iter(tgt_train_dataloader)

            src_data_x = src_data_x.float().to(device)
            src_data_y = src_data_y.float().to(device)
            tgt_data_x = tgt_data_x.float().to(device)

            optimizer.zero_grad()
            inputs = torch.cat((src_data_x, tgt_data_x), dim=0)
            features = transfer_net(base_net(inputs))
            outputs = task_net(features)

            half_batch = int(inputs.size(0) / 2)
            task_loss = torch.sqrt(task_criterion(outputs.narrow(0, 0, half_batch), src_data_y))
            transfer_loss = DAN(
                features.narrow(0, 0, int(features.size(0) / 2)),
                features.narrow(0, int(features.size(0) / 2), int(features.size(0) / 2)),
            )
            total_loss = args.mmd_weight * transfer_loss + task_loss
            total_loss.backward()
            optimizer.step()

            src_train_average_rmse += total_loss.item()
            mmd_loss_average += transfer_loss.item()

        src_train_average_rmse /= len(src_train_dataloader)
        mmd_loss_average /= len(src_train_dataloader)

        validate_rmse = None
        if (epoch + 1) % 5 == 0 or epoch == 0:
            base_net.eval()
            transfer_net.eval()
            task_net.eval()
            validate_rmse = 0.0
            with torch.no_grad():
                for tgt_data_x, tgt_data_y in tgt_validate_dataloader:
                    tgt_data_x = tgt_data_x.float().to(device)
                    tgt_data_y = tgt_data_y.float().to(device)
                    tgt_output = task_net(transfer_net(base_net(tgt_data_x)))
                    tgt_loss = torch.sqrt(task_criterion(tgt_output, tgt_data_y))
                    validate_rmse += tgt_loss.item()
            validate_rmse /= len(tgt_validate_dataloader)

            if validate_rmse < best_rmse:
                best_rmse = validate_rmse
                torch.save(base_net.state_dict(), args.checkpoint_dir / "best_BaseNet.pkl")
                torch.save(transfer_net.state_dict(), args.checkpoint_dir / "best_TransferNet.pkl")
                torch.save(task_net.state_dict(), args.checkpoint_dir / "best_TaskNet.pkl")

        row = {
            "epoch": epoch + 1,
            "source_train_rmse": src_train_average_rmse,
            "mmd_loss": mmd_loss_average,
            "validate_rmse": validate_rmse,
            "best_validate_rmse": best_rmse,
            "seconds": round(time.time() - t0, 3),
        }
        history.append(row)
        print(
            f"Epoch: [{epoch + 1}/{args.epochs}], "
            f"Source train loss: {src_train_average_rmse}, "
            f"MMD loss: {mmd_loss_average}, "
            f"tgt_best_validate_loss: {best_rmse}, "
            f"Cost {(time.time() - t0) / 60}min."
        )

    np.save(args.log_dir / "src_loss_train_64hours.npy", np.array([row["source_train_rmse"] for row in history]))
    np.save(
        args.log_dir / "total_loss_train_64hours.npy",
        np.array([row["source_train_rmse"] + row["mmd_loss"] for row in history]),
    )
    np.save(
        args.log_dir / "tgt_loss_validate_64hours.npy",
        np.array([row["validate_rmse"] for row in history if row["validate_rmse"] is not None]),
    )
    (args.log_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
