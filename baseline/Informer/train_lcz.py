import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.optim as optim

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from baseline.Informer.models.model import LCZInformerModel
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
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--e-layers", type=int, default=2)
    parser.add_argument("--d-layers", type=int, default=1)
    parser.add_argument("--d-ff", type=int, default=2048)
    parser.add_argument("--factor", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--attn", type=str, default="prob", choices=["prob", "full"])
    parser.add_argument("--embed", type=str, default="timeF")
    parser.add_argument("--freq", type=str, default="h")
    parser.add_argument("--activation", type=str, default="gelu")
    parser.add_argument("--variant", type=str, default="late_fusion", choices=["late_fusion", "lcz_film", "lcz_query", "lcz_query_city"])
    parser.add_argument("--lcz-layers", type=int, default=1)
    parser.add_argument("--distil", action="store_true")
    parser.add_argument("--no-distil", dest="distil", action="store_false")
    parser.set_defaults(distil=True)
    parser.add_argument("--mix", action="store_true")
    parser.add_argument("--no-mix", dest="mix", action="store_false")
    parser.set_defaults(mix=True)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lambda-agg", type=float, default=0.2)
    parser.add_argument("--lambda-td", type=float, default=0.05)
    parser.add_argument("--lambda-q", type=float, default=0.01)
    parser.add_argument("--lambda-data-t", type=float, default=1.0)
    parser.add_argument("--lambda-data-q", type=float, default=1.0)
    parser.add_argument("--lambda-data-td", type=float, default=1.0)
    parser.add_argument("--selected-cities", type=str, nargs="*", default=None)
    parser.add_argument("--max-sequences-per-city", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory for prebuilt LCZ sequence cache (.npz).",
    )
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-5)
    parser.add_argument(
        "--early-stop-metric",
        type=str,
        default="data",
        choices=["loss", "data"],
        help="Checkpoint/early-stop on total loss or data loss only (recommended with physics terms).",
    )
    parser.add_argument("--min-epochs", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        default="plateau",
        choices=["plateau", "cosine"],
    )
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument(
        "--target-mode",
        type=str,
        default="absolute",
        choices=["absolute", "t_delta", "persistence_residual", "forcing_residual"],
        help="Train on absolute targets, T-Tair, lag-1 residuals, or full forcing residuals.",
    )
    parser.add_argument(
        "--physics-decoder",
        type=str,
        default="independent",
        choices=["independent", "v1", "v2"],
        help="Output head for lcz_query: independent heads (default) or physics-guided v1/v2.",
    )
    parser.add_argument(
        "--physics-decoder-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier for physics decoder params (use <1 for v2 stability).",
    )
    parser.add_argument(
        "--surface-ablation",
        type=str,
        default="none",
        choices=["none", "shuffle_lcz", "urban_mean"],
        help="Negative control: shuffle LCZ surface params or replace with urban mean.",
    )
    return parser.parse_args()


def build_optimizer(model: LCZInformerModel, args) -> optim.Optimizer:
    if (
        args.variant in ("lcz_query", "lcz_query_city")
        and args.physics_decoder in ("v1", "v2")
        and args.physics_decoder_lr_mult != 1.0
        and hasattr(model, "query_output")
    ):
        decoder_params = list(model.query_output.parameters())
        decoder_ids = {id(p) for p in decoder_params}
        base_params = [p for p in model.parameters() if id(p) not in decoder_ids]
        return optim.AdamW(
            [
                {"params": base_params, "lr": args.lr},
                {"params": decoder_params, "lr": args.lr * args.physics_decoder_lr_mult},
            ],
            weight_decay=args.weight_decay,
        )
    return optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def _stats_finite(stats: dict[str, float]) -> bool:
    return all(math.isfinite(v) for v in stats.values())


def _load_checkpoint(model: LCZInformerModel, optimizer: optim.Optimizer, path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def set_learning_rate(optimizer: optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def cosine_lr(base_lr: float, epoch: int, total_epochs: int, warmup_epochs: int) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return base_lr * float(epoch + 1) / float(warmup_epochs)
    if total_epochs <= warmup_epochs:
        return base_lr
    progress = (epoch - warmup_epochs) / float(total_epochs - warmup_epochs)
    eta_min = base_lr * 0.01
    return eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * progress))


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
        seed=args.seed,
        cache_dir=args.cache_dir,
        rebuild_cache=args.rebuild_cache,
        target_mode=args.target_mode,
        surface_ablation=args.surface_ablation,
    )

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda:0")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = LCZInformerModel(
        forcing_dim=len(meta["forcing_feature_names"]),
        surface_dim=len(meta["surface_feature_names"]),
        output_dim=len(meta["target_names"]),
        seq_len=args.seq_len,
        factor=args.factor,
        d_model=args.d_model,
        n_heads=args.n_heads,
        e_layers=args.e_layers,
        d_layers=args.d_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        attn=args.attn,
        embed=args.embed,
        freq=args.freq,
        activation=args.activation,
        variant=args.variant,
        lcz_layers=args.lcz_layers,
        physics_decoder=args.physics_decoder,
        n_cities=len(meta["city_names"]),
        distil=args.distil,
        mix=args.mix,
        device=device,
    ).to(device)

    optimizer = build_optimizer(model, args)
    scheduler = (
        optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.8, patience=5)
        if args.lr_scheduler == "plateau"
        else None
    )
    best_val_metric = float("inf")
    best_epoch = 0
    epochs_since_improvement = 0
    stop_metric = args.early_stop_metric
    grad_clip = args.grad_clip if args.grad_clip > 0 else None
    nan_recovery_lr_factor = 0.5

    for epoch in range(args.epochs):
        if args.lr_scheduler == "cosine":
            base_lr = cosine_lr(args.lr, epoch, args.epochs, args.warmup_epochs)
            if len(optimizer.param_groups) == 1:
                set_learning_rate(optimizer, base_lr)
            else:
                optimizer.param_groups[0]["lr"] = base_lr
                optimizer.param_groups[1]["lr"] = base_lr * args.physics_decoder_lr_mult

        train_stats = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            meta,
            lambda_agg=args.lambda_agg,
            lambda_td=args.lambda_td,
            lambda_q=args.lambda_q,
            lambda_data_t=args.lambda_data_t,
            lambda_data_q=args.lambda_data_q,
            lambda_data_td=args.lambda_data_td,
            train_mode=True,
            max_batches=args.max_train_batches,
            grad_clip=grad_clip,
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
                lambda_data_t=args.lambda_data_t,
                lambda_data_q=args.lambda_data_q,
                lambda_data_td=args.lambda_data_td,
                train_mode=False,
                max_batches=args.max_val_batches,
            )

        if not _stats_finite(train_stats) or not _stats_finite(val_stats):
            print(
                f"Non-finite metrics at epoch {epoch + 1}; attempting recovery from best checkpoint.",
                flush=True,
            )
            if save_path.exists() and best_epoch > 0:
                _load_checkpoint(model, optimizer, save_path)
                for group in optimizer.param_groups:
                    group["lr"] = group["lr"] * nan_recovery_lr_factor
                print(
                    f"Restored epoch {best_epoch} checkpoint; reduced LR by {nan_recovery_lr_factor}.",
                    flush=True,
                )
                continue
            raise RuntimeError("Training diverged to NaN before any checkpoint was saved.")

        val_score = val_stats[stop_metric]
        if scheduler is not None:
            scheduler.step(val_score)
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch + 1}/{args.epochs}] lr={current_lr:.2e} "
            f"train={train_stats['loss']:.4f} val={val_stats['loss']:.4f} "
            f"| train(data={train_stats['data']:.4f}, agg={train_stats['agg']:.4f}, "
            f"td={train_stats['td']:.4f}, q={train_stats['q']:.4f}) "
            f"| val(data={val_stats['data']:.4f}, agg={val_stats['agg']:.4f}, "
            f"td={val_stats['td']:.4f}, q={val_stats['q']:.4f}) "
            f"| stop_metric={stop_metric}={val_score:.4f}",
            flush=True,
        )

        if val_score < (best_val_metric - args.early_stop_min_delta):
            best_val_metric = val_score
            best_epoch = epoch + 1
            epochs_since_improvement = 0
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": val_stats["loss"],
                    "best_val_metric": best_val_metric,
                    "best_val_metric_name": stop_metric,
                    "best_epoch": best_epoch,
                    "meta": meta,
                    "args": vars(args),
                },
                save_path,
            )
            print(f"Saved best checkpoint to {save_path}")
        else:
            epochs_since_improvement += 1

        if (
            args.early_stop_patience is not None
            and epoch + 1 >= args.min_epochs
            and epochs_since_improvement >= args.early_stop_patience
        ):
            print(f"Early stopping at epoch {epoch + 1}; best epoch {best_epoch}")
            break

    summary_path = save_path.with_suffix(".json")
    summary_path.write_text(
        json.dumps(
            {
                "best_val_metric": best_val_metric,
                "best_val_metric_name": stop_metric,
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
