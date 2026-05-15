#!/usr/bin/env python3
"""Torch dataset for DESI DR1 healpix coadd/redrock pairs.

The dataset intentionally yields raw stitched spectra plus pipeline redshift.
Tokenization is a separate step so the same source data can feed AION
post-training, cached-token experiments, and quick inspection utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from torch.utils.data import Dataset

from desi_io import load_spectrum


@dataclass(frozen=True)
class SpectrumIndexEntry:
    """One usable target inside a coadd FITS file."""

    coadd_path: Path
    row_idx: int
    targetid: int
    z: float
    spectype: str
    survey: str
    program: str
    healpix: int


def _decode_str(value: Any) -> str:
    """Normalize FITS byte/string values into plain Python strings."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore").strip()
    return str(value).strip()


def matching_redrock_path(coadd_path: str | Path) -> Path:
    """Return the redrock FITS path expected beside a coadd FITS path."""
    coadd_path = Path(coadd_path)
    return coadd_path.with_name(coadd_path.name.replace("coadd-", "redrock-", 1))


def _path_tags(coadd_path: Path) -> tuple[str, str, int]:
    """Extract survey/program/healpix from DESI's standard healpix path."""
    # .../healpix/<survey>/<program>/<hpixgroup>/<healpix>/coadd-...
    parts = coadd_path.parts
    try:
        i = parts.index("healpix")
        survey = parts[i + 1]
        program = parts[i + 2]
        healpix = int(parts[i + 4])
    except (ValueError, IndexError):
        survey, program, healpix = "unknown", "unknown", -1
    return survey, program, healpix


class SpectraDataset(Dataset):
    """Dataset over DESI coadd files joined to redrock redshifts."""

    def __init__(
        self,
        data_root: str | Path = "desi_dr1_data",
        spectypes: tuple[str, ...] = ("GALAXY", "QSO", "STAR"),
        require_zwarn_zero: bool = True,
        z_min: float = 0.0,
        z_max: float = 1.0,
        max_items: int | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.spectypes = tuple(s.upper() for s in spectypes)
        self.require_zwarn_zero = require_zwarn_zero
        self.z_min = z_min
        self.z_max = z_max
        self.entries = self._build_index(max_items=max_items)

        if not self.entries:
            raise RuntimeError(
                f"No usable spectra found under {self.data_root}. "
                "Run download_desi.py --healpix and check redrock files exist."
            )

    def _build_index(self, max_items: int | None) -> list[SpectrumIndexEntry]:
        entries: list[SpectrumIndexEntry] = []
        coadd_paths = sorted(self.data_root.rglob("coadd-*.fits"))

        for coadd_path in coadd_paths:
            redrock_path = matching_redrock_path(coadd_path)
            if not redrock_path.exists():
                continue

            survey, program, healpix = _path_tags(coadd_path)
            with fits.open(coadd_path, memmap=True) as coadd_hdul:
                targetids = np.asarray(coadd_hdul["FIBERMAP"].data["TARGETID"])

            with fits.open(redrock_path, memmap=True) as redrock_hdul:
                rr = redrock_hdul["REDSHIFTS"].data
                rr_by_targetid = {int(tid): i for i, tid in enumerate(rr["TARGETID"])}

                for row_idx, targetid in enumerate(targetids):
                    rr_idx = rr_by_targetid.get(int(targetid))
                    if rr_idx is None:
                        continue

                    z = float(rr["Z"][rr_idx])
                    zwarn = int(rr["ZWARN"][rr_idx])
                    spectype = _decode_str(rr["SPECTYPE"][rr_idx]).upper()

                    if self.require_zwarn_zero and zwarn != 0:
                        continue
                    if spectype not in self.spectypes:
                        continue
                    if not np.isfinite(z) or z < self.z_min or z > self.z_max:
                        continue

                    entries.append(
                        SpectrumIndexEntry(
                            coadd_path=coadd_path,
                            row_idx=row_idx,
                            targetid=int(targetid),
                            z=z,
                            spectype=spectype,
                            survey=survey,
                            program=program,
                            healpix=healpix,
                        )
                    )
                    if max_items is not None and len(entries) >= max_items:
                        return entries

        return entries

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        wave, flux, ivar, mask = load_spectrum(entry.coadd_path, entry.row_idx)
        return {
            "wave": wave.astype(np.float32, copy=False),
            "flux": flux.astype(np.float32, copy=False),
            "ivar": ivar.astype(np.float32, copy=False),
            "mask": (mask != 0),
            "z": np.float32(entry.z),
            "targetid": entry.targetid,
            "spectype": entry.spectype,
            "survey": entry.survey,
            "program": entry.program,
            "healpix": entry.healpix,
            "coadd_path": str(entry.coadd_path),
            "row_idx": entry.row_idx,
        }

    def summary(self) -> dict[str, Any]:
        z = np.array([e.z for e in self.entries], dtype=np.float32)
        spectypes, counts = np.unique([e.spectype for e in self.entries], return_counts=True)
        healpix, hp_counts = np.unique([e.healpix for e in self.entries], return_counts=True)
        return {
            "n_spectra": len(self.entries),
            "z_min": float(z.min()),
            "z_median": float(np.median(z)),
            "z_max": float(z.max()),
            "spectype_counts": dict(zip(spectypes.tolist(), counts.tolist(), strict=True)),
            "healpix_counts": dict(zip(healpix.tolist(), hp_counts.tolist(), strict=True)),
        }
