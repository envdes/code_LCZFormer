"""Physics-guided training loop for LCZ models."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from utils.tools import inverse_scale, inverse_standardize


def _as_tensor(values: list[float] | np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(values, device=device, dtype=dtype)


def inverse_targets(
    scaled: torch.Tensor,
    meta: dict[str, Any],
    *,
    scaler_key: str = "target_scaler",
) -> torch.Tensor:
    scaler = meta[scaler_key]
    device = scaled.device
    dtype = scaled.dtype
    mean = _as_tensor(scaler["mean"], device, dtype)
    std = _as_tensor(scaler["std_safe"], device, dtype)
    zmin = _as_tensor(scaler["zmin"], device, dtype)
    zmax = _as_tensor(scaler["zmax"], device, dtype)
    z = inverse_scale(scaled, zmin, zmax)
    return inverse_standardize(z, mean, std)


def inverse_forcing_channel(
    forcing_scaled: torch.Tensor,
    meta: dict[str, Any],
    channel_name: str,
) -> torch.Tensor:
    """Recover one physical forcing channel; last dim is feature index or seq step."""
    if channel_name == "Tair" and "tair_forcing_index" in meta:
        idx = int(meta["tair_forcing_index"])
    else:
        idx = meta["forcing_feature_names"].index(channel_name)
    channel = forcing_scaled[..., idx]
    scaler = meta["forcing_scaler"]
    device = channel.device
    dtype = channel.dtype
    mean = _as_tensor([scaler["mean"][idx]], device, dtype)
    std = _as_tensor([scaler["std_safe"][idx]], device, dtype)
    zmin = _as_tensor([scaler["zmin"][idx]], device, dtype)
    zmax = _as_tensor([scaler["zmax"][idx]], device, dtype)
    z = inverse_scale(channel, zmin, zmax)
    return inverse_standardize(z, mean, std)


def bootstrap_abs_from_forcing(forcing_prev_scaled: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
    """Label-free absolute state at t-1 from DATM forcing only; shape [B, C]."""
    target_names = meta["target_names"]
    idx_t = target_names.index("target_t2m_c")
    idx_q = target_names.index("target_q2m_kgkg")
    idx_td = target_names.index("target_td2m_c")
    tair = inverse_forcing_channel(forcing_prev_scaled, meta, "Tair")
    qair = inverse_forcing_channel(forcing_prev_scaled, meta, "Qair")
    psurf = inverse_forcing_channel(forcing_prev_scaled, meta, "PSurf")
    td = _dewpoint_c(tair, qair, psurf)
    out = torch.zeros(
        (*forcing_prev_scaled.shape[:-1], len(target_names)),
        device=forcing_prev_scaled.device,
        dtype=forcing_prev_scaled.dtype,
    )
    out[..., idx_t] = tair
    out[..., idx_q] = qair
    out[..., idx_td] = td
    return out


def forcing_baseline_abs(forcing_scaled: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
    """Label-free absolute LCZ baseline from same-step forcing; shape [B, S, C]."""
    target_names = meta["target_names"]
    idx_t = target_names.index("target_t2m_c")
    idx_q = target_names.index("target_q2m_kgkg")
    idx_td = target_names.index("target_td2m_c")
    tair = inverse_forcing_channel(forcing_scaled, meta, "Tair")
    qair = inverse_forcing_channel(forcing_scaled, meta, "Qair")
    psurf = inverse_forcing_channel(forcing_scaled, meta, "PSurf")
    td = _dewpoint_c(tair, qair, psurf)
    out = torch.zeros(
        (*forcing_scaled.shape[:-1], len(target_names)),
        device=forcing_scaled.device,
        dtype=forcing_scaled.dtype,
    )
    out[..., idx_t] = tair
    out[..., idx_q] = qair
    out[..., idx_td] = td
    return out


def compose_absolute_pred_phys(
    pred_scaled: torch.Tensor,
    forcing_scaled: torch.Tensor | None,
    meta: dict[str, Any],
    *,
    forcing_prev_scaled: torch.Tensor | None = None,
    climatology_phys: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map model outputs to physical units."""
    mode = meta.get("target_mode", "absolute")
    pred_phys = inverse_targets(pred_scaled, meta)

    if mode == "t_delta":
        if forcing_scaled is None:
            return pred_phys
        idx_t = meta["target_names"].index("target_t2m_c")
        tair = inverse_forcing_tair(forcing_scaled, meta)
        tair = tair.unsqueeze(-1).expand(*pred_phys.shape[:-1])
        pred_phys = pred_phys.clone()
        pred_phys[..., idx_t] = pred_phys[..., idx_t] + tair
        return pred_phys

    if mode == "forcing_residual":
        if forcing_scaled is None:
            return pred_phys
        baseline = forcing_baseline_abs(forcing_scaled, meta)
        return pred_phys + baseline.unsqueeze(2)

    if mode == "forcing_residual_clim":
        if forcing_scaled is None or climatology_phys is None:
            raise ValueError("forcing_residual_clim requires forcing and climatology_phys")
        baseline = forcing_baseline_abs(forcing_scaled, meta)
        return pred_phys + baseline.unsqueeze(2) + climatology_phys

    if mode == "persistence_residual":
        if forcing_prev_scaled is None:
            raise ValueError(
                "persistence_residual requires forcing_prev_scaled for label-free reconstruction"
            )
        delta_phys = pred_phys
        bootstrap = bootstrap_abs_from_forcing(forcing_prev_scaled, meta)
        out = delta_phys.clone()
        out[:, 0, :, :] = delta_phys[:, 0, :, :] + bootstrap[:, None, :]
        for step in range(1, delta_phys.shape[1]):
            out[:, step, :, :] = delta_phys[:, step, :, :] + out[:, step - 1, :, :]
        return out

    return pred_phys


def compose_absolute_true_phys(
    targets_scaled: torch.Tensor,
    forcing_scaled: torch.Tensor | None,
    meta: dict[str, Any],
    *,
    targets_abs_scaled: torch.Tensor | None = None,
) -> torch.Tensor:
    if meta.get("target_mode") in ("persistence_residual", "forcing_residual_clim"):
        if targets_abs_scaled is None:
            raise ValueError(f"{meta.get('target_mode')} requires targets_abs")
        return inverse_targets(targets_abs_scaled, meta, scaler_key="target_abs_scaler")
    return compose_absolute_pred_phys(targets_scaled, forcing_scaled, meta)


def inverse_forcing_tair(forcing_scaled: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
    """Recover physical Tair (°C) from scaled forcing; shape [..., seq_len]."""
    return inverse_forcing_channel(forcing_scaled, meta, "Tair")


def _dewpoint_c(temp_c: torch.Tensor, qair: torch.Tensor, psurf_pa: torch.Tensor) -> torch.Tensor:
    vapor_pa = (qair * psurf_pa) / torch.clamp(0.622 + 0.378 * qair, min=1e-12)
    vapor_hpa = torch.clamp(vapor_pa / 100.0, min=1e-6)
    gamma = torch.log(vapor_hpa / 6.112)
    return 243.04 * gamma / (17.625 - gamma)


def _masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    diff = (pred - target) ** 2
    weight = mask.unsqueeze(1).float()
    if sample_weight is not None:
        weight = weight * sample_weight[:, None, None].to(device=pred.device, dtype=pred.dtype)
    denom = weight.sum().clamp_min(1.0)
    return (diff * weight).sum() / denom


def compute_losses(
    pred: torch.Tensor,
    targets: torch.Tensor,
    lcz_frac: torch.Tensor,
    lcz_mask: torch.Tensor,
    meta: dict[str, Any],
    *,
    forcing: torch.Tensor | None = None,
    targets_abs: torch.Tensor | None = None,
    forcing_prev: torch.Tensor | None = None,
    climatology_phys: torch.Tensor | None = None,
    lambda_data_t: float = 1.0,
    lambda_data_q: float = 1.0,
    lambda_data_td: float = 1.0,
    lambda_agg: float = 0.2,
    lambda_agg_t: float | None = None,
    lambda_agg_q: float | None = None,
    lambda_agg_td: float | None = None,
    lambda_td_phys: float = 0.05,
    lambda_q_phys: float = 0.01,
    lambda_td_gap: float = 0.0,
    lambda_urban_td_gap: float = 0.0,
    sample_weight: torch.Tensor | None = None,
    joint_rmse_scale_t: float = 0.6215,
    joint_rmse_scale_q: float = 0.000535,
    joint_rmse_scale_td: float = 0.912,
) -> dict[str, torch.Tensor]:
    lambda_agg_t = lambda_agg if lambda_agg_t is None else lambda_agg_t
    lambda_agg_q = lambda_agg if lambda_agg_q is None else lambda_agg_q
    lambda_agg_td = lambda_agg if lambda_agg_td is None else lambda_agg_td

    target_names = meta["target_names"]
    idx_t = target_names.index("target_t2m_c")
    idx_q = target_names.index("target_q2m_kgkg")
    idx_td = target_names.index("target_td2m_c")

    data_t = _masked_mse(pred[..., idx_t], targets[..., idx_t], lcz_mask, sample_weight=sample_weight)
    data_q = _masked_mse(pred[..., idx_q], targets[..., idx_q], lcz_mask, sample_weight=sample_weight)
    data_td = _masked_mse(pred[..., idx_td], targets[..., idx_td], lcz_mask, sample_weight=sample_weight)
    data = lambda_data_t * data_t + lambda_data_q * data_q + lambda_data_td * data_td

    pred_phys = compose_absolute_pred_phys(
        pred, forcing, meta, forcing_prev_scaled=forcing_prev, climatology_phys=climatology_phys
    )
    true_phys = compose_absolute_true_phys(targets, forcing, meta, targets_abs_scaled=targets_abs)
    weights = torch.relu(lcz_frac) * lcz_mask.float()
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)

    pred_urb = (pred_phys * weights.unsqueeze(1).unsqueeze(-1)).sum(dim=2)
    true_urb = (true_phys * weights.unsqueeze(1).unsqueeze(-1)).sum(dim=2)
    agg_t = F.mse_loss(pred_urb[..., idx_t], true_urb[..., idx_t])
    agg_q = F.mse_loss(pred_urb[..., idx_q], true_urb[..., idx_q])
    agg_td = F.mse_loss(pred_urb[..., idx_td], true_urb[..., idx_td])
    agg = lambda_agg_t * agg_t + lambda_agg_q * agg_q + lambda_agg_td * agg_td

    td_pred = pred_phys[..., idx_td]
    t_pred = pred_phys[..., idx_t]
    td_true = true_phys[..., idx_td]
    td_violation = torch.relu(td_pred - t_pred)
    td_phys = (td_violation * lcz_mask.unsqueeze(1).float()).sum() / lcz_mask.float().sum().clamp_min(1.0)

    q_pred = pred_phys[..., idx_q]
    q_violation = torch.relu(-q_pred)
    q_phys = (q_violation * lcz_mask.unsqueeze(1).float()).sum() / lcz_mask.float().sum().clamp_min(1.0)

    phys_t_mse = _masked_mse(pred_phys[..., idx_t], true_phys[..., idx_t], lcz_mask, sample_weight=sample_weight)
    phys_t_rmse = torch.sqrt(phys_t_mse.clamp_min(1e-12))
    phys_q_mse = _masked_mse(pred_phys[..., idx_q], true_phys[..., idx_q], lcz_mask, sample_weight=sample_weight)
    phys_q_rmse = torch.sqrt(phys_q_mse.clamp_min(1e-12))
    phys_td_mse = _masked_mse(pred_phys[..., idx_td], true_phys[..., idx_td], lcz_mask, sample_weight=sample_weight)
    phys_td_rmse = torch.sqrt(phys_td_mse.clamp_min(1e-12))

    scale_t = float(joint_rmse_scale_t)
    scale_q = float(joint_rmse_scale_q)
    scale_td = float(joint_rmse_scale_td)
    joint_phys_rmse = (phys_t_rmse / scale_t + phys_q_rmse / scale_q + phys_td_rmse / scale_td) / 3.0

    td_gap = F.relu(td_pred - td_true)
    td_gap_loss = (td_gap * lcz_mask.unsqueeze(1).float()).sum() / lcz_mask.float().sum().clamp_min(1.0)

    urb_td_gap = F.relu(pred_urb[..., idx_td] - true_urb[..., idx_td]).mean()

    total = (
        data
        + agg
        + lambda_td_phys * td_phys
        + lambda_q_phys * q_phys
        + lambda_td_gap * td_gap_loss
        + lambda_urban_td_gap * urb_td_gap
    )
    return {
        "loss": total,
        "data": data.detach(),
        "agg": agg.detach(),
        "td": td_phys.detach(),
        "q": q_phys.detach(),
        "phys_t_rmse": phys_t_rmse.detach(),
        "phys_q_rmse": phys_q_rmse.detach(),
        "phys_td_rmse": phys_td_rmse.detach(),
        "joint_phys_rmse": joint_phys_rmse.detach(),
        "td_gap": td_gap_loss.detach(),
        "urban_td_gap": urb_td_gap.detach(),
    }


def _normalize_loss_kwargs(loss_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Map legacy baseline kwargs (lambda_td/lambda_q) to compute_losses names."""
    out = dict(loss_kwargs)
    if "lambda_td" in out and "lambda_td_phys" not in out:
        out["lambda_td_phys"] = out.pop("lambda_td")
    else:
        out.pop("lambda_td", None)
    if "lambda_q" in out and "lambda_q_phys" not in out:
        out["lambda_q_phys"] = out.pop("lambda_q")
    else:
        out.pop("lambda_q", None)
    return out


def forward_lcz_model(model, forcing, surface, lcz_frac, lcz_mask, city_idx=None):
    """Call LCZ model; pass city_idx when the variant uses city tokens."""
    if getattr(model, "use_city_token", False):
        if city_idx is None:
            raise ValueError("Model requires city_idx but batch did not provide it.")
        return model(forcing, surface, lcz_frac, lcz_mask, city_idx=city_idx)
    return model(forcing, surface, lcz_frac, lcz_mask)


def run_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    meta: dict[str, Any],
    *,
    train_mode: bool = True,
    max_batches: int | None = None,
    grad_clip: float | None = None,
    **loss_kwargs,
) -> dict[str, float]:
    if train_mode:
        model.train()
    else:
        model.eval()

    loss_kwargs = _normalize_loss_kwargs(loss_kwargs)
    city_loss_weights = loss_kwargs.pop("city_loss_weights", None)
    city_weight_tensor = None
    if train_mode and city_loss_weights is not None:
        city_weight_tensor = torch.as_tensor(city_loss_weights, device=device, dtype=torch.float32)
    stat_keys = ("loss", "data", "agg", "td", "q", "phys_t_rmse", "phys_q_rmse", "phys_td_rmse", "joint_phys_rmse", "td_gap", "urban_td_gap")
    # Accumulate on device; a single host sync per epoch instead of one per metric per batch.
    totals = torch.zeros(len(stat_keys), dtype=torch.float64, device=device)
    n_batches = 0
    target_mode = meta.get("target_mode", "absolute")
    non_blocking = device.type == "cuda"

    def _to(x):
        return None if x is None else x.to(device, non_blocking=non_blocking)

    for batch in loader:
        forcing, surface, lcz_frac, lcz_mask, targets, city_idx, *_rest = batch
        targets_abs = forcing_prev = climatology = None
        if target_mode == "persistence_residual" and len(batch) >= 10:
            targets_abs, forcing_prev = _rest[-2], _rest[-1]
        elif target_mode == "forcing_residual_clim" and len(batch) >= 10:
            targets_abs, climatology = _rest[-2], _rest[-1]
        forcing, surface, lcz_frac, lcz_mask, targets, city_idx = (
            _to(forcing), _to(surface), _to(lcz_frac), _to(lcz_mask), _to(targets), _to(city_idx)
        )
        targets_abs, forcing_prev, climatology = _to(targets_abs), _to(forcing_prev), _to(climatology)
        sample_weight = None
        if city_weight_tensor is not None:
            sample_weight = city_weight_tensor.to(targets.dtype)[city_idx]

        with torch.set_grad_enabled(train_mode):
            pred = forward_lcz_model(model, forcing, surface, lcz_frac, lcz_mask, city_idx=city_idx)
            losses = compute_losses(
                pred,
                targets,
                lcz_frac,
                lcz_mask,
                meta,
                forcing=forcing,
                targets_abs=targets_abs,
                forcing_prev=forcing_prev,
                climatology_phys=climatology,
                sample_weight=sample_weight,
                **loss_kwargs,
            )
            if train_mode and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                if grad_clip is not None and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        totals += torch.stack([losses[k].detach().to(torch.float64) for k in stat_keys])
        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break

    if n_batches == 0:
        raise RuntimeError("Empty dataloader in run_epoch.")
    means = (totals / n_batches).tolist()
    return dict(zip(stat_keys, means))
