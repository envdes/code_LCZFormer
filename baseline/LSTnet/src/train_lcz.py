import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.optim as optim

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from baseline.LSTnet.src.LSTNet import LCZLSTNetModel
from baseline.common_lcz import get_data, run_epoch
from utils.tools import set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datapath", type=str, required=True)
    parser.add_argument("--holdout-city", type=str, default=None)
    parser.add_argument("--save-path", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hid-cnn", type=int, default=128)
    parser.add_argument("--hid-rnn", type=int, default=128)
    parser.add_argument("--cnn-kernel", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lambda-agg", type=float, default=0.2)
    parser.add_argument("--lambda-td", type=float, default=0.05)
    parser.add_argument("--lambda-q", type=float, default=0.01)
    parser.add_argument("--selected-cities", type=str, nargs="*", default=None)
    parser.add_argument("--max-sequences-per-city", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=41)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, meta = get_data(
        args.datapath,
        bs=args.batch_size,
        seq_len=args.seq_len,
        holdout_city=args.holdout_city,
        selected_cities=args.selected_cities,
        max_sequences_per_city=args.max_sequences_per_city,
        num_workers=args.num_workers,
    )

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda:0")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = LCZLSTNetModel(
        forcing_dim=len(meta["forcing_feature_names"]),
        surface_dim=len(meta["surface_feature_names"]),
        output_dim=len(meta["target_names"]),
        window=args.seq_len,
        hid_cnn=args.hid_cnn,
        hid_rnn=args.hid_rnn,
        cnn_kernel=args.cnn_kernel,
        dropout=args.dropout,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.8, patience=5)
    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(args.epochs):
        train_stats = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            meta,
            lambda_agg=args.lambda_agg,
            lambda_td=args.lambda_td,
            lambda_q=args.lambda_q,
            train_mode=True,
            max_batches=args.max_train_batches,
        )
        with torch.no_grad():
            val_stats = run_epoch(
                model,
                val_loader,
                optimizer,
                device,
                meta,
                lambda_agg=args.lambda_agg,
                lambda_td=args.lambda_td,
                lambda_q=args.lambda_q,
                train_mode=False,
                max_batches=args.max_val_batches,
            )

        scheduler.step(val_stats["loss"])
        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"train={train_stats['loss']:.4f} val={val_stats['loss']:.4f} "
            f"| train(data={train_stats['data']:.4f}, agg={train_stats['agg']:.4f}, "
            f"td={train_stats['td']:.4f}, q={train_stats['q']:.4f}) "
            f"| val(data={val_stats['data']:.4f}, agg={val_stats['agg']:.4f}, "
            f"td={val_stats['td']:.4f}, q={val_stats['q']:.4f})"
        )

        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            best_epoch = epoch + 1
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "meta": meta,
                    "args": vars(args),
                },
                save_path,
            )
            print(f"Saved best checkpoint to {save_path}")

    summary_path = save_path.with_suffix(".json")
    summary_path.write_text(
        json.dumps(
            {
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "meta": meta,
                "args": vars(args),
            },
            indent=2,
        )
    )
    print("Training finished.")


if __name__ == "__main__":
    main()
