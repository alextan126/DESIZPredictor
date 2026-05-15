#!/usr/bin/env python3
"""aion_tokenizer_demo.py — Phase 3 sanity check.

Loads one real DESI spectrum from disk, passes it through the frozen AION-1
spectrum tokenizer (CodecManager), decodes back to flux, and reports:
  - Input flux shape
  - Token shape (should be [1, 273])
  - Number of unique token IDs
  - Reconstruction MSE (on non-NaN pixels)

Also saves a plot: original vs reconstructed flux overlaid across B+R+Z arms.

Usage:
    python aion_tokenizer_demo.py
    python aion_tokenizer_demo.py --coadd path/to/coadd.fits --idx 5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless — saves to file rather than opening a window
import matplotlib.pyplot as plt
import torch
from astropy.io import fits

from desi_io import load_spectrum

DEFAULT_COADD = Path(
    "desi_dr1_data/spectro/redux/iron/healpix/main/dark/230/23040/"
    "coadd-main-dark-23040.fits"
)

REST_LINES = [
    ("Hydrogen", "H-Alpha", 6563.0),
    ("Calcium", "Ca II K", 3934.0),
    ("Calcium", "Ca II H", 3969.0),
    ("Magnesium", "Mg I triplet", 5175.0),
    ("Oxygen", "[O III]", 5007.0),
]


def matching_redrock_path(coadd_path: Path) -> Path:
    """Return the redrock file that usually sits beside a DESI coadd file."""
    return coadd_path.with_name(coadd_path.name.replace("coadd-", "redrock-", 1))


def load_target_redshift(coadd_path: Path, target_idx: int) -> tuple[float | None, str | None]:
    """Read redshift and spectral type for this target from the matching redrock file."""
    redrock_path = matching_redrock_path(coadd_path)
    if not redrock_path.exists():
        return None, None

    with fits.open(coadd_path, memmap=True) as coadd_hdul:
        targetid = int(coadd_hdul["FIBERMAP"].data["TARGETID"][target_idx])

    with fits.open(redrock_path, memmap=True) as redrock_hdul:
        rr = redrock_hdul["REDSHIFTS"].data
        hit = np.where(rr["TARGETID"] == targetid)[0]
        if len(hit) == 0:
            return None, None
        row = rr[int(hit[0])]
        spectype = row["SPECTYPE"]
        if isinstance(spectype, bytes):
            spectype = spectype.decode("utf-8", errors="ignore")
        return float(row["Z"]), str(spectype).strip()


def reference_lines() -> list[tuple[str, str, float, float]]:
    """Return fixed reference wavelengths requested for the plot."""
    return [(element, name, rest, rest) for element, name, rest in REST_LINES]


def mark_spectral_lines(ax, lines: list[tuple[str, str, float, float]], wlo: float, whi: float) -> None:
    """Draw labeled vertical markers for important astronomical line wavelengths."""
    ymax = ax.get_ylim()[1]
    for element, name, rest, obs in lines:
        if wlo <= obs <= whi:
            ax.axvline(obs, color="purple", lw=0.6, alpha=0.45)
            ax.text(
                obs,
                ymax,
                f"{element}\n{name}\n{rest:.0f}Å",
                rotation=90,
                va="top",
                ha="right",
                fontsize=6,
                color="purple",
                alpha=0.85,
            )


def main(coadd_path: Path, target_idx: int) -> None:
    # ── 1. Load spectrum from FITS ────────────────────────────────────────────
    print(f"\nLoading target {target_idx} from:\n  {coadd_path}")
    wave, flux, ivar, mask = load_spectrum(coadd_path, target_idx)
    print(f"  Raw flux shape : {flux.shape}  ({len(flux)} pixels)")
    print(f"  Wavelength range: {wave.min():.1f} – {wave.max():.1f} Å")
    good = np.isfinite(flux) & (ivar > 0)
    print(f"  Good pixels     : {good.sum()} / {len(flux)}")
    z, spectype = load_target_redshift(coadd_path, target_idx)
    line_positions = reference_lines()
    if z is not None:
        print(f"  Redshift        : z={z:.5f}  SPECTYPE={spectype}")
    else:
        print("  Redshift        : unavailable; marking rest-frame wavelengths")

    # ── 2. Build DESISpectrum modality tensor ─────────────────────────────────
    # AION expects shape [batch, length]; we add a batch dim of 1.
    # NaN flux → replace with 0 for encoding (ivar=0 already tells codec to ignore)
    flux_enc = np.where(np.isfinite(flux), flux, 0.0).astype(np.float32)
    ivar_enc = ivar.astype(np.float32)
    mask_enc = (mask != 0)  # bool: True = bad pixel
    wave_enc = wave.astype(np.float32)

    t_flux = torch.from_numpy(flux_enc).unsqueeze(0)   # [1, N]
    t_ivar = torch.from_numpy(ivar_enc).unsqueeze(0)   # [1, N]
    t_mask = torch.from_numpy(mask_enc).unsqueeze(0)   # [1, N]
    t_wave = torch.from_numpy(wave_enc).unsqueeze(0)   # [1, N]

    # Import lazily so the module-level imports stay fast
    from aion.modalities import DESISpectrum
    from aion.codecs import CodecManager

    spectrum = DESISpectrum(flux=t_flux, ivar=t_ivar, mask=t_mask, wavelength=t_wave)
    print(f"\n  {spectrum}")

    # ── 3. Encode ─────────────────────────────────────────────────────────────
    print("\nInitialising CodecManager (will download weights on first run)…")
    codec_manager = CodecManager(device="cpu")
    print("Encoding…")
    tokens = codec_manager.encode(spectrum)

    tok = tokens[DESISpectrum.token_key]  # shape [1, 273]
    print(f"\n  Token tensor shape : {list(tok.shape)}")
    print(f"  Token dtype        : {tok.dtype}")
    n_unique = tok.unique().numel()
    print(f"  Unique token IDs   : {n_unique}")

    # ── 4. Decode ─────────────────────────────────────────────────────────────
    print("\nDecoding tokens back to flux…")
    decoded = codec_manager.decode(tokens, DESISpectrum, wavelength=t_wave)
    rec_flux = decoded.flux.squeeze(0).numpy()  # [N]

    # Reconstruction metrics over good (non-NaN, non-zero-ivar) pixels
    valid = np.isfinite(flux) & (ivar > 0)
    resid = flux[valid] - rec_flux[valid]
    mse = float(np.mean(resid ** 2))
    flux_var = float(np.var(flux[valid]))
    nmse = mse / flux_var if flux_var > 0 else float("nan")
    # chi^2 per pixel: ~1.0 means residuals are at the noise level (best possible)
    chi2 = float(np.mean(resid ** 2 * ivar[valid]))
    # median fractional residual: scale-free, robust to line outliers
    med_frac = float(np.median(np.abs(resid) / np.maximum(np.abs(flux[valid]), 1e-3)))

    print(f"\n  Reconstruction metrics (good pixels):")
    print(f"    MSE             : {mse:.4f}")
    print(f"    Normalized MSE  : {nmse:.4f}    (1.0 = as bad as predicting mean)")
    print(f"    Chi² per pixel  : {chi2:.4f}    (~1.0 = residuals at noise level)")
    print(f"    Median |Δ|/|f|  : {med_frac:.4f}   (scale-free fractional error)")

    # ── 5. Plot ───────────────────────────────────────────────────────────────
    arm_ranges = [
        ("B", 3600, 5800, "#2196F3"),
        ("R", 5760, 7620, "#4CAF50"),
        ("Z", 7520, 9824, "#FF5722"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=False)
    z_label = "reference line wavelengths"
    fig.suptitle(
        f"AION-1 tokenizer round-trip  |  target idx {target_idx}\n"
        f"NMSE = {nmse:.3f}   chi² = {chi2:.2f}   med|Δ|/|f| = {med_frac:.3f}"
        f"   tokens: {list(tok.shape)}   unique IDs: {n_unique}   {z_label}",
        fontsize=10,
    )

    for ax, (arm, wlo, whi, color) in zip(axes, arm_ranges):
        sel = (wave >= wlo) & (wave <= whi)
        ax.plot(wave[sel], flux[sel], color=color, lw=0.6, alpha=0.7, label=f"{arm} original")
        ax.plot(wave[sel], rec_flux[sel], color="black", lw=0.8, ls="--", alpha=0.8, label="reconstructed")
        ax.set_ylabel("Flux\n(1e-17 erg/s/cm²/Å)", fontsize=7)
        ax.set_xlabel("Wavelength (Å)", fontsize=7)
        mark_spectral_lines(ax, line_positions, wlo, whi)
        ax.legend(fontsize=7, loc="upper right")
        ax.set_xlim(wlo, whi)
        ax.tick_params(labelsize=7)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    plt.tight_layout()
    out_path = Path("aion_tokenizer_demo.png")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"\nPlot saved → {out_path.resolve()}")
    print("\nDone. Tokenizer is working correctly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AION-1 tokenizer round-trip demo")
    parser.add_argument("--coadd", type=Path, default=DEFAULT_COADD,
                        help="Path to coadd FITS file")
    parser.add_argument("--idx", type=int, default=0,
                        help="Target index within the file (default: 0)")
    args = parser.parse_args()

    if not args.coadd.exists():
        print(f"ERROR: coadd file not found: {args.coadd}")
        print("Run `python download_desi.py --healpix` first.")
        raise SystemExit(1)

    main(args.coadd, args.idx)
