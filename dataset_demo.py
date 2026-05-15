#!/usr/bin/env python3
"""Quick sanity check for SpectraDataset."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from dataset import SpectraDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the DESI SpectraDataset")
    parser.add_argument("--data-root", type=Path, default=Path("desi_dr1_data"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-items", type=int, default=None)
    args = parser.parse_args()

    dataset = SpectraDataset(data_root=args.data_root, max_items=args.max_items)
    summary = dataset.summary()

    print("\nSpectraDataset")
    print(f"  data_root : {args.data_root}")
    print(f"  spectra   : {summary['n_spectra']}")
    print(
        "  z range   : "
        f"{summary['z_min']:.4f} .. {summary['z_max']:.4f} "
        f"(median {summary['z_median']:.4f})"
    )
    print(f"  spectypes : {summary['spectype_counts']}")
    print(f"  healpix   : {summary['healpix_counts']}")

    first = dataset[0]
    last = dataset[len(dataset) - 1]
    for label, item in (("first", first), ("last", last)):
        good = np.isfinite(item["flux"]) & (item["ivar"] > 0)
        print(
            f"  {label:<5}    : TARGETID={item['targetid']} "
            f"{item['spectype']} z={float(item['z']):.4f} "
            f"pixels={item['flux'].shape[0]} good={int(good.sum())}"
        )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    t0 = time.perf_counter()
    batch = next(iter(loader))
    dt = time.perf_counter() - t0
    print("\nDataLoader batch")
    print(f"  elapsed   : {dt:.3f} s")
    print(f"  flux      : {tuple(batch['flux'].shape)}")
    print(f"  ivar      : {tuple(batch['ivar'].shape)}")
    print(f"  mask      : {tuple(batch['mask'].shape)}")
    print(f"  z         : {tuple(batch['z'].shape)}")


if __name__ == "__main__":
    main()
