#!/usr/bin/env python3
"""Train UCFormer / LCZTransformer on lcz_transformer_paper_1h parquet."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.optim as optim

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.UCformer import LCZTransformerModel
from src.dataloader_lcz import get_data
from src.lcz_pipeline import run_epoch
from utils.tools import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train LCZTransformer / UCFormer")
    parser.add_argument("--datapath", type=str, required=True)
    parser.add_argument("--holdout-city", type=str, default=None)
    parser.add_argument("--selected-cities", type=str, nargs="*", default=None)
    parser.add_argument("--save-path", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--num-time-layers", type=int, default=4)
    parser.add_argument("--num-lcz-layers", type=int, default=1)
    parser.add_argument("--ffn-hidden", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--city-lcz-bias",
        action="store_true",
        help="Add a small city x LCZ correction bias head on model residual outputs.",
    )
    parser.add_argument(
        "--condition-adapter",
        action="store_true",
        help="Add a condition-aware residual adapter over dynamic forcing inputs.",
    )
    parser.add_argument(
        "--city-temporal-moe",
        action="store_true",
        help="Add city-gated temporal LCZ residual expert heads.",
    )
    parser.add_argument(
        "--moe-experts",
        type=int,
        default=4,
        help="Number of city-temporal MoE experts.",
    )
    parser.add_argument(
        "--model-variant",
        type=str,
        default="cross_attn_v3_pe",
        choices=[
            "concat_v1",
            "lcz_query_pe",
            "cross_attn_v2",
            "cross_attn_v2_pe",
            "cross_attn_v3_pe",
        ],
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lambda-agg", type=float, default=0.1)
    parser.add_argument("--lambda-td", type=float, default=0.05)
    parser.add_argument("--lambda-q", type=float, default=0.01)
    parser.add_argument("--lambda-data-t", type=float, default=1.0)
    parser.add_argument("--lambda-data-q", type=float, default=1.0)
    parser.add_argument("--lambda-data-td", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-sequences-per-city", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory for prebuilt LCZ sequence cache (.npz). Reused on later runs.",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Ignore existing cache and rebuild sequence tensors.",
    )
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=15)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    parser.add_argument(
        "--early-stop-metric",
        type=str,
        default="loss",
        choices=["loss", "data", "phys_t_rmse", "phys_q_rmse", "phys_td_rmse", "joint_phys_rmse"],
        help="Validation metric for checkpointing and early stopping.",
    )
    parser.add_argument(
        "--joint-rmse-scale-t",
        type=float,
        default=0.6215,
        help="T RMSE scale (K) for joint_phys_rmse early-stop metric.",
    )
    parser.add_argument(
        "--joint-rmse-scale-q",
        type=float,
        default=0.000535,
        help="q RMSE scale (kg/kg) for joint_phys_rmse early-stop metric.",
    )
    parser.add_argument(
        "--joint-rmse-scale-td",
        type=float,
        default=0.912,
        help="Td RMSE scale (K) for joint_phys_rmse early-stop metric.",
    )
    parser.add_argument(
        "--lambda-td-gap",
        type=float,
        default=0.0,
        help="Weight for penalizing Td predictions above observed Td.",
    )
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=0,
        help="Minimum epochs before early stopping can trigger.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Max gradient norm; set 0 to disable.",
    )
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        default="plateau",
        choices=["plateau", "cosine"],
    )
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint to initialize model weights before training.",
    )
    parser.add_argument(
        "--city-loss-weights",
        type=str,
        default=None,
        help="Comma-separated city:weight entries applied to training loss, e.g. Newyork:3.",
    )
    parser.add_argument(
        "--target-mode",
        type=str,
        default="absolute",
        choices=["absolute", "t_delta", "persistence_residual", "forcing_residual", "forcing_residual_clim"],
        help="Train on absolute targets, T-Tair, lag-1 residuals, forcing residuals, or climatology anomalies.",
    )
    parser.add_argument(
        "--physics-decoder",
        type=str,
        default="v1",
        choices=["v1", "v2"],
        help="Physics-guided decoder: v1=independent heads, v2=coupled cross-attn (paper Eq. 10-12).",
    )
    parser.add_argument(
        "--surface-ablation",
        type=str,
        default="none",
        choices=["none", "shuffle_lcz", "urban_mean"],
        help="Negative control: shuffle LCZ surface params or replace with urban mean.",
    )
    parser.add_argument(
        "--surface-feature-set",
        type=str,
        default="all",
        choices=["all", "core", "paper"],
        help="Surface feature subset: all keeps the existing behavior; core keeps morphology/thermal essentials.",
    )
    parser.add_argument(
        "--forcing-feature-set",
        type=str,
        default="all",
        choices=["all", "paper", "condition", "condition_roll"],
        help="Forcing feature subset: all, paper, condition, or condition_roll (condition + rolling means).",
    )
    return parser.parse_args()


def parse_city_loss_weights(spec: str | None, city_names: list[str]) -> list[float] | None:
    if not spec:
        return None
    weights = {city: 1.0 for city in city_names}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid --city-loss-weights entry: {item!r}")
        city, value = item.split(":", 1)
        city = city.strip()
        if city not in weights:
            raise ValueError(f"Unknown city in --city-loss-weights: {city!r}; known={city_names}")
        weights[city] = float(value)
    return [weights[city] for city in city_names]


def load_init_checkpoint(model: torch.nn.Module, checkpoint_path: str) -> None:
    init_ckpt = torch.load(checkpoint_path, map_location="cpu")
    src_state = init_ckpt["model_state_dict"]
    dst_state = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    skipped_shape: list[str] = []
    for key, value in src_state.items():
        if key not in dst_state:
            continue
        if value.shape != dst_state[key].shape:
            skipped_shape.append(key)
            continue
        compatible[key] = value
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(
        f"Initialized from {checkpoint_path}: "
        f"loaded={len(compatible)}/{len(src_state)} keys, "
        f"skipped_shape={len(skipped_shape)}, "
        f"missing={len(missing)}, unexpected={len(unexpected)}",
        flush=True,
    )
    if skipped_shape:
        print(f"  shape-skipped: {', '.join(skipped_shape)}", flush=True)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda:0")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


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
        surface_feature_set=args.surface_feature_set,
        forcing_feature_set=args.forcing_feature_set,
    )

    device = resolve_device(args.device)
    model = LCZTransformerModel(
        forcing_dim=len(meta["forcing_feature_names"]),
        surface_dim=len(meta["surface_feature_names"]),
        output_dim=len(meta["target_names"]),
        d_model=args.d_model,
        heads=args.heads,
        num_time_layers=args.num_time_layers,
        num_lcz_layers=args.num_lcz_layers,
        ffn_hidden=args.ffn_hidden,
        dropout=args.dropout,
        variant=args.model_variant,
        physics_decoder=args.physics_decoder,
        n_cities=meta.get("n_cities", len(meta.get("city_names", []))),
        use_city_lcz_bias=args.city_lcz_bias,
        use_condition_adapter=args.condition_adapter,
        use_city_temporal_moe=args.city_temporal_moe,
        moe_experts=args.moe_experts,
    ).to(device)
    if args.init_checkpoint:
        load_init_checkpoint(model, args.init_checkpoint)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (
        optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.8, patience=5)
        if args.lr_scheduler == "plateau"
        else None
    )

    loss_kwargs = {
        "lambda_agg": args.lambda_agg,
        "lambda_td_phys": args.lambda_td,
        "lambda_q_phys": args.lambda_q,
        "lambda_data_t": args.lambda_data_t,
        "lambda_data_q": args.lambda_data_q,
        "lambda_data_td": args.lambda_data_td,
        "lambda_td_gap": args.lambda_td_gap,
        "joint_rmse_scale_t": args.joint_rmse_scale_t,
        "joint_rmse_scale_q": args.joint_rmse_scale_q,
        "joint_rmse_scale_td": args.joint_rmse_scale_td,
    }
    city_loss_weights = parse_city_loss_weights(args.city_loss_weights, meta.get("city_names", []))
    grad_clip = args.grad_clip if args.grad_clip > 0 else None

    best_val_metric = float("inf")
    best_epoch = 0
    epochs_since_improvement = 0
    stop_metric = args.early_stop_metric

    for epoch in range(args.epochs):
        if args.lr_scheduler == "cosine":
            set_learning_rate(optimizer, cosine_lr(args.lr, epoch, args.epochs, args.warmup_epochs))

        train_stats = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            meta,
            train_mode=True,
            max_batches=args.max_train_batches,
            grad_clip=grad_clip,
            city_loss_weights=city_loss_weights,
            **loss_kwargs,
        )
        with torch.no_grad():
            val_stats = run_epoch(
                model,
                val_loader,
                optimizer,
                device,
                meta,
                train_mode=False,
                max_batches=args.max_val_batches,
                **loss_kwargs,
            )

        val_score = val_stats[stop_metric]
        if scheduler is not None:
            scheduler.step(val_score)
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch + 1}/{args.epochs}] lr={current_lr:.2e} "
            f"train={train_stats['loss']:.4f} val={val_stats['loss']:.4f} "
            f"| train(data={train_stats['data']:.4f}, agg={train_stats['agg']:.4f}, "
            f"td={train_stats['td']:.4f}, q={train_stats['q']:.4f}, "
            f"Tphys={train_stats['phys_t_rmse']:.4f}, Qphys={train_stats['phys_q_rmse']:.6f}, "
            f"Tdphys={train_stats['phys_td_rmse']:.4f}, joint={train_stats['joint_phys_rmse']:.4f}) "
            f"| val(data={val_stats['data']:.4f}, agg={val_stats['agg']:.4f}, "
            f"td={val_stats['td']:.4f}, q={val_stats['q']:.4f}, "
            f"Tphys={val_stats['phys_t_rmse']:.4f}, Qphys={val_stats['phys_q_rmse']:.6f}, "
            f"Tdphys={val_stats['phys_td_rmse']:.4f}, joint={val_stats['joint_phys_rmse']:.4f}) "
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
