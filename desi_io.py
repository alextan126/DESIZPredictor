"""desi_io.py — Shared DESI spectrum loader.

Provides a single entry point for loading and stitching B/R/Z arms from a
DESI DR1 coadd FITS file into a single (wavelength, flux, ivar, mask) tuple.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits


def load_spectrum(
    coadd_path: str | Path,
    target_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and stitch B+R+Z arms for one target from a coadd FITS file.

    Parameters
    ----------
    coadd_path:
        Path to a `coadd-*.fits` file produced by the DESI DR1 pipeline.
    target_idx:
        Row index within the file (0-based).

    Returns
    -------
    wave : float32 array, shape (N,)
        Wavelength in Angstroms, sorted ascending.
    flux : float32 array, shape (N,)
        Flux in 1e-17 erg/s/cm²/Å. Masked pixels set to NaN.
    ivar : float32 array, shape (N,)
        Inverse variance. Masked pixels set to 0.
    mask : uint8 array, shape (N,)
        Combined bitmask (0 = good pixel).
    """
    coadd_path = Path(coadd_path)
    with fits.open(coadd_path, memmap=True) as hdul:
        arms = {}
        for arm in ("B", "R", "Z"):
            arms[arm] = {
                "wave": hdul[f"{arm}_WAVELENGTH"].data.astype(np.float32),
                "flux": hdul[f"{arm}_FLUX"].data[target_idx].astype(np.float32),
                "ivar": hdul[f"{arm}_IVAR"].data[target_idx].astype(np.float32),
                "mask": hdul[f"{arm}_MASK"].data[target_idx],
            }

    parts_w, parts_f, parts_iv, parts_mk = [], [], [], []
    for arm_data in arms.values():
        w = arm_data["wave"]
        f = arm_data["flux"].copy()
        iv = arm_data["ivar"].copy()
        mk = arm_data["mask"]
        # Masked pixels are uninformative — zero ivar, NaN flux
        bad = mk != 0
        f[bad] = np.nan
        iv[bad] = 0.0
        parts_w.append(w)
        parts_f.append(f)
        parts_iv.append(iv)
        parts_mk.append(mk)

    wave = np.concatenate(parts_w)
    flux = np.concatenate(parts_f)
    ivar = np.concatenate(parts_iv)
    mask = np.concatenate(parts_mk)

    # Sort by wavelength (arms are already sorted but concatenation breaks order
    # in the small overlap regions between B/R and R/Z)
    order = np.argsort(wave)
    return wave[order], flux[order], ivar[order], mask[order]
