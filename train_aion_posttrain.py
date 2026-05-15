#!/usr/bin/env python3
"""Post-train AION-base on DESI spectra with redshift always masked.

This script fine-tunes the pretrained AION transformer. It does NOT tokenize
raw FITS spectra directly; it expects `tokenize_aion_cache.py` to have already
created `aion_desi_tokens.pt` with:
  - tok_spectrum_desi: integer spectrum tokens, shape [N, 273]
  - tok_z: integer redshift tokens, shape [N, 1]

The project-specific idea is the mask: AION never sees tok_z as input, so it
has to infer redshift from the DESI spectrum tokens every training step.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from aion_posttrain_utils import (
    CachedTokenDataset,
    autocast_context,
    batch_to_input_dict,
    count_parameters,
    load_aion_base,
    make_always_mask_z,
    posttrain_loss,
    redshift_metrics,
    select_device,
)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None,
) -> dict[str, float]:
    from aion.modalities import DESISpectrum, Z

    # eval() disables training-only behavior such as dropout. The decorator
    # above also tells PyTorch not to store activations for backpropagation.
    model.eval()
    totals = {"mae": 0.0, "rmse": 0.0, "median_abs": 0.0, "token_acc": 0.0}
    n_batches = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        # Convert the DataLoader batch into the exact dict AION expects:
        # {"tok_spectrum_desi": [B, 273], "tok_z": [B, 1]} on the GPU/CPU.
        tokens = batch_to_input_dict(batch, device)

        # During evaluation, hide z but keep the full spectrum visible. This
        # measures redshift prediction from spectral context, not reconstruction.
        input_mask = make_always_mask_z(tokens, spectrum_mask_prob=0.0)
        with autocast_context(device):
            # AION returns raw logits for the requested target modalities.
            # Logits are unnormalized scores; metrics convert them to predictions.
            logits = model(tokens, target_modality=[DESISpectrum, Z], input_mask=input_mask)
        metrics = redshift_metrics(logits, batch["z"])
        for key in totals:
            totals[key] += metrics[key]
        n_batches += 1

    # Put the model back in train mode before returning to the training loop.
    model.train()
    return {key: value / max(n_batches, 1) for key, value in totals.items()}


def save_checkpoint(
    output_dir: Path,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"aion_posttrain_step_{step:06d}.pt"

    # state_dict() stores tensors, not Python objects. Saving both model and
    # optimizer state lets `--resume` continue with AdamW momentum intact.
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
        },
        path,
    )
    print(f"\nsaved checkpoint: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AION-base DESI post-training")
    parser.add_argument("--cache", type=Path, default=Path("aion_desi_tokens.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/aion_posttrain"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lambda-z", type=float, default=5.0)
    parser.add_argument("--spectrum-mask-prob", type=float, default=0.15)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    # Prefer CUDA on the DGX Spark, fall back to MPS/CPU when developing locally.
    device = select_device(args.device)

    # CachedTokenDataset reads aion_desi_tokens.pt and creates a deterministic
    # train/validation split. No FITS I/O happens during training.
    train_ds = CachedTokenDataset(args.cache, split="train", val_fraction=args.val_fraction)
    val_ds = CachedTokenDataset(args.cache, split="val", val_fraction=args.val_fraction)

    # DataLoader batches examples into tensors. shuffle=True is important for
    # SGD-style training; drop_last=True keeps every train batch the same shape.
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    from aion.modalities import DESISpectrum, Z

    # Load pretrained AION-base and move it to the selected device. train=True
    # calls model.train(), enabling gradient-based fine-tuning.
    model = load_aion_base(device=device, train=True)
    total, trainable = count_parameters(model)

    # AdamW is the standard optimizer for transformer fine-tuning. Weight decay
    # mildly discourages overfitting on the small DESI subset.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    step = 0
    if args.resume is not None:
        # map_location=device loads checkpoint tensors directly onto the target
        # device. weights_only=False is needed because the checkpoint includes
        # optimizer state and argparse values, not just model weights.
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step = int(checkpoint["step"])
        print(f"resumed from {args.resume} at step {step}")

    print("AION-base post-training")
    print(f"  device       : {device}")
    print(f"  params       : {total / 1e6:.1f}M total, {trainable / 1e6:.1f}M trainable")
    print(f"  train / val  : {len(train_ds)} / {len(val_ds)}")
    print(f"  batch/accum  : {args.batch_size} / {args.grad_accum}")
    print(f"  max steps    : {args.max_steps}")

    # Gradients accumulate on parameters until zero_grad() is called. Starting
    # clean avoids accidentally using stale gradients after resume/setup.
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(total=args.max_steps, initial=step, desc="post-train")

    # `step` counts mini-batches here. With grad_accum=4, four mini-batches
    # produce one optimizer update, so max_steps=1000 means ~250 weight updates.
    while step < args.max_steps:
        for batch in train_loader:
            # Move token IDs to the device and format them for AION.
            tokens = batch_to_input_dict(batch, device)

            # Core project mechanism:
            #   - tok_z is masked for every sample, every step.
            #   - 15% of spectrum tokens are also masked for reconstruction.
            input_mask = make_always_mask_z(tokens, spectrum_mask_prob=args.spectrum_mask_prob)

            # On CUDA this uses bf16 autocast, reducing memory and usually
            # speeding up transformer math. On CPU/MPS it is a no-op.
            with autocast_context(device):
                # Forward pass. The model sees the masked input tokens and is
                # asked to predict both DESI spectrum tokens and redshift tokens.
                logits = model(tokens, target_modality=[DESISpectrum, Z], input_mask=input_mask)

                # Loss = spectral token cross-entropy + lambda_z * z cross-entropy.
                # lambda_z upweights redshift because it is the central objective.
                loss, metrics = posttrain_loss(logits, tokens, input_mask, lambda_z=args.lambda_z)

                # Divide before backward so accumulated gradients have the same
                # scale as a single large batch of size batch_size * grad_accum.
                scaled_loss = loss / args.grad_accum

            # Backward pass: PyTorch computes d(loss)/d(parameter) for every
            # trainable AION weight and adds it into .grad buffers.
            scaled_loss.backward()

            if (step + 1) % args.grad_accum == 0:
                # Prevent a rare large batch from causing an unstable update.
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                # Apply AdamW update using accumulated gradients, then clear
                # gradients before accumulating the next effective batch.
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            step += 1
            progress.update(1)
            progress.set_postfix(
                loss=f"{metrics['loss']:.3f}",
                z=f"{metrics['z_loss']:.3f}",
                acc=f"{metrics['z_token_acc']:.3f}",
            )

            if step % args.eval_every == 0:
                # Validation is intentionally cheap: only a limited number of
                # batches, full spectrum visible, z hidden.
                eval_metrics = evaluate(model, val_loader, device, max_batches=args.eval_batches)
                print(f"\nstep {step} eval: {eval_metrics}")

            if step % args.save_every == 0:
                # Periodic checkpoint so training can resume if interrupted.
                save_checkpoint(args.output_dir, step, model, optimizer, args)

            if step >= args.max_steps:
                break

    progress.close()

    # Always write one final checkpoint even if max_steps is not a save interval.
    save_checkpoint(args.output_dir, step, model, optimizer, args)


if __name__ == "__main__":
    main()
