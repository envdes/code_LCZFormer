import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.optim as optim

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from baseline.common_lcz import get_data, run_epoch
from baseline.Transformer.Transformer import TransformerClimateModel
from utils.tools import set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datapath", type=str, required=True)
    parser.add_argument("--holdout-city", type=str, default=None)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--model-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-encoder-layers", type=int, default=6)
    parser.add_argument("--feedforward-dim", type=int, default=512)
    parser.add_argument("--dropout-rate", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lambda-agg", type=float, default=0.2)
    parser.add_argument("--lambda-td", type=float, default=0.05)
    parser.add_argument("--lambda-q", type=float, default=0.01)
    parser.add_argument("--lambda-data-t", type=float, default=1.0)
    parser.add_argument("--lambda-data-q", type=float, default=1.0)
    parser.add_argument("--lambda-data-td", type=float, default=1.0)
    parser.add_argument("--lambda-agg-t", type=float, default=None)
    parser.add_argument("--lambda-agg-q", type=float, default=None)
    parser.add_argument("--lambda-agg-td", type=float, default=None)
    parser.add_argument("--lambda-td-phys", type=float, default=None)
    parser.add_argument("--lambda-q-phys", type=float, default=None)
    parser.add_argument("--lambda-td-gap", type=float, default=0.0)
    parser.add_argument("--lambda-urban-td-gap", type=float, default=0.0)
    parser.add_argument("--warmup-epochs-agg", type=int, default=0)
    parser.add_argument("--warmup-lambda-agg", type=float, default=None)
    parser.add_argument("--warmup-lambda-td", type=float, default=None)
    parser.add_argument("--warmup-lambda-q", type=float, default=None)
    parser.add_argument("--ramp-start-epoch", type=int, default=None)
    parser.add_argument("--ramp-end-epoch", type=int, default=None)
    parser.add_argument("--warmup-lambda-agg-t", type=float, default=None)
    parser.add_argument("--warmup-lambda-agg-q", type=float, default=None)
    parser.add_argument("--warmup-lambda-agg-td", type=float, default=None)
    parser.add_argument("--warmup-lambda-td-phys", type=float, default=None)
    parser.add_argument("--warmup-lambda-q-phys", type=float, default=None)
    parser.add_argument("--warmup-lambda-td-gap", type=float, default=None)
    parser.add_argument("--warmup-lambda-urban-td-gap", type=float, default=None)
    parser.add_argument("--selected-cities", type=str, nargs="*", default=None)
    parser.add_argument("--max-sequences-per-city", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=None)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=41)
    return parser.parse_args()


def resolve_loss_weights(args, epoch_idx):
    ramp_start = args.ramp_start_epoch if args.ramp_start_epoch is not None else args.warmup_epochs_agg
    ramp_end = args.ramp_end_epoch if args.ramp_end_epoch is not None else args.warmup_epochs_agg

    def blend_value(base_value, warmup_value):
        start_value = base_value if warmup_value is None else warmup_value
        if epoch_idx < ramp_start:
            return start_value
        if ramp_end <= ramp_start:
            return base_value
        if epoch_idx >= ramp_end:
            return base_value
        progress = (epoch_idx - ramp_start + 1) / float(ramp_end - ramp_start + 1)
        return start_value + (base_value - start_value) * progress

    return {
        "lambda_agg": blend_value(args.lambda_agg, args.warmup_lambda_agg),
        "lambda_td": blend_value(args.lambda_td, args.warmup_lambda_td),
        "lambda_q": blend_value(args.lambda_q, args.warmup_lambda_q),
        "lambda_data_t": args.lambda_data_t,
        "lambda_data_q": args.lambda_data_q,
        "lambda_data_td": args.lambda_data_td,
        "lambda_agg_t": blend_value(args.lambda_agg_t if args.lambda_agg_t is not None else args.lambda_agg, args.warmup_lambda_agg_t),
        "lambda_agg_q": blend_value(args.lambda_agg_q if args.lambda_agg_q is not None else args.lambda_agg, args.warmup_lambda_agg_q),
        "lambda_agg_td": blend_value(args.lambda_agg_td if args.lambda_agg_td is not None else args.lambda_agg, args.warmup_lambda_agg_td),
        "lambda_td_phys": blend_value(args.lambda_td_phys if args.lambda_td_phys is not None else args.lambda_td, args.warmup_lambda_td_phys),
        "lambda_q_phys": blend_value(args.lambda_q_phys if args.lambda_q_phys is not None else args.lambda_q, args.warmup_lambda_q_phys),
        "lambda_td_gap": blend_value(args.lambda_td_gap, args.warmup_lambda_td_gap),
        "lambda_urban_td_gap": blend_value(args.lambda_urban_td_gap, args.warmup_lambda_urban_td_gap),
    }


def main():
    args = parse_args()
    set_seed(args.seed)

    save_path = args.save_path or str(Path(__file__).resolve().parents[2] / "checkpoints" / "transformer_lcz.pt")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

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

    model = TransformerClimateModel(
        forcing_dim=len(meta["forcing_feature_names"]),
        surface_dim=len(meta["surface_feature_names"]),
        output_dim=len(meta["target_names"]),
        model_dim=args.model_dim,
        num_heads=args.num_heads,
        num_encoder_layers=args.num_encoder_layers,
        feedforward_dim=args.feedforward_dim,
        dropout_rate=args.dropout_rate,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.8, patience=5)
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_since_improvement = 0

    for epoch in range(args.epochs):
        loss_weights = resolve_loss_weights(args, epoch)
        train_stats = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            meta,
            **loss_weights,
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
                **loss_weights,
                train_mode=False,
                max_batches=args.max_val_batches,
            )

        scheduler.step(val_stats["loss"])
        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"train={train_stats['loss']:.4f} val={val_stats['loss']:.4f} "
            f"| lambda(data_td={loss_weights['lambda_data_td']:.3f}, "
            f"agg_t={loss_weights['lambda_agg_t']:.3f}, agg_q={loss_weights['lambda_agg_q']:.3f}, "
            f"agg_td={loss_weights['lambda_agg_td']:.3f}, td_phys={loss_weights['lambda_td_phys']:.3f}, "
            f"q_phys={loss_weights['lambda_q_phys']:.3f}, td_gap={loss_weights['lambda_td_gap']:.3f}, "
            f"urban_td_gap={loss_weights['lambda_urban_td_gap']:.3f}) "
            f"| train(data={train_stats['data']:.4f}, agg={train_stats['agg']:.4f}, "
            f"td={train_stats['td']:.4f}, q={train_stats['q']:.4f}, "
            f"td_gap={train_stats['td_gap']:.4f}, urban_td_gap={train_stats['urban_td_gap']:.4f}) "
            f"| val(data={val_stats['data']:.4f}, agg={val_stats['agg']:.4f}, "
            f"td={val_stats['td']:.4f}, q={val_stats['q']:.4f}, "
            f"td_gap={val_stats['td_gap']:.4f}, urban_td_gap={val_stats['urban_td_gap']:.4f})"
        )

        if val_stats["loss"] < (best_val_loss - args.early_stop_min_delta):
            best_val_loss = val_stats["loss"]
            best_epoch = epoch + 1
            epochs_since_improvement = 0
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "meta": meta,
                    "args": vars(args),
                },
                save_path,
            )
            print(f"Saved best checkpoint to {save_path}")
        else:
            epochs_since_improvement += 1

        if args.early_stop_patience is not None and epochs_since_improvement >= args.early_stop_patience:
            print(
                f"Early stopping triggered at epoch {epoch + 1}; "
                f"best epoch was {best_epoch} with val={best_val_loss:.4f}"
            )
            break

    summary_path = Path(save_path).with_suffix(".json")
    summary_path.write_text(
        json.dumps(
            {"best_val_loss": best_val_loss, "best_epoch": best_epoch, "meta": meta, "args": vars(args)},
            indent=2,
        )
    )
    print("Training finished.")


if __name__ == "__main__":
    main()
