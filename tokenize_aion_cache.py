#!/usr/bin/env python3
"""Pre-tokenize DESI spectra with the frozen AION codecs.

This makes post-training much cheaper: training reads small integer token
tensors instead of re-running the spectral codec every batch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from aion_posttrain_utils import SPEC_KEY, Z_KEY, select_device
from dataset import SpectraDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AION token cache for DESI spectra")
    parser.add_argument("--data-root", type=Path, default=Path("desi_dr1_data"))
    parser.add_argument("--out", type=Path, default=Path("aion_desi_tokens.pt"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--z-max", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    dataset = SpectraDataset(data_root=args.data_root, max_items=args.max_items, z_max=args.z_max)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    from aion.codecs import CodecManager
    from aion.modalities import DESISpectrum, Z

    codec_manager = CodecManager(device=device)
    spec_chunks: list[torch.Tensor] = []
    ztok_chunks: list[torch.Tensor] = []
    z_chunks: list[torch.Tensor] = []
    targetid_chunks: list[torch.Tensor] = []

    for batch in tqdm(loader, desc="tokenizing"):
        flux = torch.nan_to_num(batch["flux"].to(device=device, dtype=torch.float32), nan=0.0)
        ivar = batch["ivar"].to(device=device, dtype=torch.float32)
        mask = batch["mask"].to(device=device, dtype=torch.bool)
        wave = batch["wave"].to(device=device, dtype=torch.float32)
        z = batch["z"].to(device=device, dtype=torch.float32).view(-1)

        spectrum = DESISpectrum(flux=flux, ivar=ivar, mask=mask, wavelength=wave)
        redshift = Z(value=z)
        tokens = codec_manager.encode(spectrum, redshift)

        spec_chunks.append(tokens[SPEC_KEY].cpu().to(torch.int16))
        ztok_chunks.append(tokens[Z_KEY].cpu().to(torch.int16).view(-1, 1))
        z_chunks.append(z.cpu())
        targetid_chunks.append(batch["targetid"].cpu().long())

    cache = {
        SPEC_KEY: torch.cat(spec_chunks, dim=0),
        Z_KEY: torch.cat(ztok_chunks, dim=0),
        "z": torch.cat(z_chunks, dim=0),
        "targetid": torch.cat(targetid_chunks, dim=0),
        "meta": {
            "data_root": str(args.data_root),
            "z_max": args.z_max,
            "n_spectra": len(dataset),
            "spec_key": SPEC_KEY,
            "z_key": Z_KEY,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, args.out)
    print(f"saved {len(dataset)} spectra to {args.out}")
    print(f"  {SPEC_KEY}: {tuple(cache[SPEC_KEY].shape)}")
    print(f"  {Z_KEY}: {tuple(cache[Z_KEY].shape)}")


if __name__ == "__main__":
    main()
