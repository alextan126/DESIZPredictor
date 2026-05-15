#!/usr/bin/env python3
"""Evaluate vanilla AION-base redshift prediction with z always masked."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from aion_posttrain_utils import (
    Z_KEY,
    CachedTokenDataset,
    autocast_context,
    batch_to_input_dict,
    load_aion_base,
    make_always_mask_z,
    redshift_metrics,
    select_device,
    z_token_to_value,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot AION-base redshift check")
    parser.add_argument("--cache", type=Path, default=Path("aion_desi_tokens.pt"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--split", default="val", choices=["train", "val", "all"])
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Optional post-training checkpoint to evaluate instead of vanilla AION-base")
    parser.add_argument("--plot", type=Path, default=Path("redshift_pred_vs_actual.png"),
                        help="Output PNG for predicted-z vs actual-z scatter")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    dataset = CachedTokenDataset(args.cache, split=args.split, val_fraction=args.val_fraction)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    from aion.modalities import DESISpectrum, Z

    model = load_aion_base(device=device, train=False)
    label = "AION-base zero-shot"
    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        label = f"checkpoint step {checkpoint.get('step', '?')}"
    totals = {"mae": 0.0, "rmse": 0.0, "median_abs": 0.0, "token_acc": 0.0}
    n_batches = 0
    actual_z: list[torch.Tensor] = []
    pred_z: list[torch.Tensor] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="zero-shot")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            tokens = batch_to_input_dict(batch, device)
            input_mask = make_always_mask_z(tokens, spectrum_mask_prob=0.0)
            with autocast_context(device):
                logits = model(tokens, target_modality=[DESISpectrum, Z], input_mask=input_mask)
            metrics = redshift_metrics(logits, batch["z"])
            pred_tokens = logits[Z_KEY].argmax(dim=-1).view(-1).cpu()
            pred_z.append(z_token_to_value(pred_tokens))
            actual_z.append(batch["z"].float().cpu().view(-1))
            for key in totals:
                totals[key] += metrics[key]
            n_batches += 1

    print("\nAION-base zero-shot, z always masked")
    print(f"  cache   : {args.cache}")
    print(f"  split   : {args.split} ({len(dataset)} rows)")
    print(f"  device  : {device}")
    for key, value in totals.items():
        print(f"  {key:<10}: {value / max(n_batches, 1):.6f}")

    actual = torch.cat(actual_z).numpy()
    predicted = torch.cat(pred_z).numpy()
    lo = float(min(actual.min(), predicted.min()))
    hi = float(max(actual.max(), predicted.max()))

    fig, ax = plt.subplots(figsize=(6, 6))
    err = abs(predicted - actual)
    scatter = ax.scatter(actual, predicted, c=err, s=18, alpha=0.75, cmap="viridis")
    ax.plot([lo, hi], [lo, hi], color="black", lw=1.0, ls="--", label="perfect prediction")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual DESI redshift z")
    ax.set_ylabel("Predicted AION redshift z")
    ax.set_title(f"Predicted vs actual redshift\n{label}, {len(actual)} spectra")
    ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(scatter, ax=ax, label="absolute error |pred - actual|")
    fig.tight_layout()
    fig.savefig(args.plot, dpi=150)
    print(f"  plot     : {args.plot.resolve()}")


if __name__ == "__main__":
    main()
