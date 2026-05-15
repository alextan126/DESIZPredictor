#!/usr/bin/env python3
"""One-batch AION-base post-training smoke test."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from aion_posttrain_utils import (
    SPEC_KEY,
    Z_KEY,
    CachedTokenDataset,
    autocast_context,
    batch_to_input_dict,
    load_aion_base,
    make_always_mask_z,
    posttrain_loss,
    select_device,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one AION post-training step")
    parser.add_argument("--cache", type=Path, default=Path("aion_desi_tokens.pt"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lambda-z", type=float, default=5.0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    dataset = CachedTokenDataset(args.cache, split="all")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    batch = next(iter(loader))

    from aion.modalities import DESISpectrum, Z

    model = load_aion_base(device=device, train=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    tokens = batch_to_input_dict(batch, device)
    input_mask = make_always_mask_z(tokens)

    with autocast_context(device):
        logits = model(tokens, target_modality=[DESISpectrum, Z], input_mask=input_mask)
        loss, metrics = posttrain_loss(logits, tokens, input_mask, lambda_z=args.lambda_z)

    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    print("smoke step ok")
    print(f"  device          : {device}")
    print(f"  {SPEC_KEY} input : {tuple(tokens[SPEC_KEY].shape)}")
    print(f"  {Z_KEY} input    : {tuple(tokens[Z_KEY].shape)}")
    print(f"  {SPEC_KEY} logits: {tuple(logits[SPEC_KEY].shape)}")
    print(f"  {Z_KEY} logits   : {tuple(logits[Z_KEY].shape)}")
    print(f"  metrics         : {metrics}")


if __name__ == "__main__":
    main()
