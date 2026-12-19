#!/usr/bin/env python3
"""Aggregate Table-1-style RMSE/MESS metrics from city-LCZ CSV exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_table1_row(name: str, csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    w = df["samples"].astype(float)
    w = w / w.sum()
    t_rmse = float((df["t_rmse_k"] * w).sum())
    q_rmse = float((df["q_rmse_gkg"] * w).sum())
    td_rmse = float((df["td_rmse_k"] * w).sum())
    t_mess = float((df["t_mess"] * w).sum())
    q_mess = float((df["q_mess"] * w).sum())
    td_mess = float((df["td_mess"] * w).sum())
    return {
        "method": name,
        "mess_agg": t_mess + q_mess + td_mess,
        "t_rmse_k": t_rmse,
        "t_mess": t_mess,
        "q_rmse_gkg": q_rmse,
        "q_mess": q_mess,
        "td_rmse_k": td_rmse,
        "td_mess": td_mess,
        "n_city_lcz": len(df),
        "n_samples": int(df["samples"].sum()),
        "csv": str(csv_path),
    }


def fmt_row(r: dict, bold_best: dict | None = None) -> str:
    def cell(key, prec=4):
        val = r[key]
        s = f"{val:.{prec}f}"
        if bold_best and abs(val - bold_best.get(key, float("inf"))) < 1e-9:
            return f"**{s}**"
        return s

    return (
        f"| {r['method']} | {cell('mess_agg')} | {cell('t_rmse_k')} | {cell('t_mess')} | "
        f"{cell('q_rmse_gkg')} | {cell('q_mess')} | {cell('td_rmse_k')} | {cell('td_mess')} |"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True, help="experiments root or list of name=csv pairs")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    args = parser.parse_args()

    rows = []
    root = Path(args.root)
    if root.is_dir():
        for csv in sorted(root.rglob("best_test_rmse_mess_by_city_lcz.csv")):
            rel = csv.parent.parent.name
            if csv.parent.parent.parent.name not in (".", "experiments_1h", "compare_recipe1", "lczformer_opt"):
                rel = f"{csv.parent.parent.parent.name}/{rel}"
            rows.append(load_table1_row(rel, csv))
    else:
        raise SystemExit("Provide experiments directory via --root")

    if not rows:
        print("No metrics CSV files found.")
        return

    rows.sort(key=lambda r: r["mess_agg"], reverse=True)
    best = {
        "mess_agg": max(r["mess_agg"] for r in rows),
        "t_rmse_k": min(r["t_rmse_k"] for r in rows),
        "t_mess": max(r["t_mess"] for r in rows),
        "q_rmse_gkg": min(r["q_rmse_gkg"] for r in rows),
        "q_mess": max(r["q_mess"] for r in rows),
        "td_rmse_k": min(r["td_rmse_k"] for r in rows),
        "td_mess": max(r["td_mess"] for r in rows),
    }

    header = (
        "| Method | MESS_agg ↑ | T RMSE ↓ (K) | T MESS ↑ | q RMSE ↓ (g/kg) | q MESS ↑ | Td RMSE ↓ (K) | Td MESS ↑ |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep] + [fmt_row(r, best) for r in rows]
    md = "\n".join(lines)
    print(md)

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(rows, indent=2))
    if args.output_md:
        Path(args.output_md).write_text(md + "\n")


if __name__ == "__main__":
    main()
