#!/usr/bin/env python3
"""Run redshift inference with a trained AION DESI checkpoint.

The model consumes token caches produced by tokenize_aion_cache.py. To run on
new DESI spectra, first download/tokenize the spectra, then pass the resulting
cache here with --cache.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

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
    select_device,
    z_token_to_value,
)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Predict DESI redshift from cached AION spectrum tokens")
    parser.add_argument("--cache", type=Path, default=Path("aion_desi_tokens.pt"))
    parser.add_argument("--checkpoint", type=Path, default=Path("aion_posttrain_step_005000.pt"))
    parser.add_argument("--out", type=Path, default=Path("redshift_predictions.csv"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--split", default="all", choices=["train", "val", "all"])
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--max-batches", type=int, default=None, help="Optional limit for quick smoke tests")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    dataset = CachedTokenDataset(args.cache, split=args.split, val_fraction=args.val_fraction)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    from aion.modalities import DESISpectrum, Z

    model = load_aion_base(device=device, train=False)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["targetid", "true_z", "pred_z", "abs_error"])

        rows_written = 0
        for batch_idx, batch in enumerate(tqdm(loader, desc="predicting")):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break

            tokens = batch_to_input_dict(batch, device)
            input_mask = make_always_mask_z(tokens, spectrum_mask_prob=0.0)

            with autocast_context(device):
                logits = model(tokens, target_modality=[DESISpectrum, Z], input_mask=input_mask)

            pred_tokens = logits[Z_KEY].argmax(dim=-1).view(-1).cpu()
            pred_z = z_token_to_value(pred_tokens)
            true_z = batch["z"].float().cpu().view(-1)
            targetid = batch["targetid"].long().cpu().view(-1)

            for tid, actual, predicted in zip(targetid, true_z, pred_z, strict=True):
                err = abs(float(predicted) - float(actual))
                writer.writerow([int(tid), float(actual), float(predicted), err])
                rows_written += 1

    print(f"wrote {rows_written} predictions to {args.out}")


if __name__ == "__main__":
    main()
