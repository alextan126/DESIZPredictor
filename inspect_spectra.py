#!/usr/bin/env python3
"""
inspect_spectra.py  –  Inspect and visualize DESI DR1 spectra.

Reads coadded spectra FITS files (downloaded by download_desi.py) and
produces a rich set of diagnostics:

  1. Data-model summary    – lists all FITS extensions and shapes
  2. Fibermap overview     – per-target metadata (TARGETID, RA, DEC, …)
  3. Redshift catalog      – joins with redrock fits (z, SPECTYPE, ZWARN)
  4. S/N summary           – median S/N per band for the whole file
  5. Spectrum plots        – individual B+R+Z stitched spectrum for selected targets
  6. Galaxy grid           – 3×3 grid of random galaxy spectra
  7. Redshift histogram    – distribution of galaxy redshifts
  8. S/N vs redshift       – scatter plot coloured by spectral type

Usage
-----
  # Inspect the default sample file (after running download_desi.py --healpix):
  python inspect_spectra.py

  # Inspect a specific coadd file:
  python inspect_spectra.py --coadd path/to/coadd-main-dark-23040.fits

  # Inspect all downloaded healpix pixels:
  python inspect_spectra.py --all --data-dir ./desi_dr1_data

  # Show only the FITS data model (no plots):
  python inspect_spectra.py --summary-only

  # Plot N random galaxies:
  python inspect_spectra.py --plot-n 12

FITS structure of a DR1 coadd file
------------------------------------
  HDU  0  PRIMARY        – empty, header only
  HDU  1  FIBERMAP       – binary table, one row per target
  HDU  2  EXP_FIBERMAP   – binary table, one row per exposure
  HDU  3  B_WAVELENGTH   – 1-D float32, wavelength in Å (blue arm, 3600–5800 Å)
  HDU  4  B_FLUX         – 2-D float32 [n_targets × n_wave], 1e-17 erg/s/cm²/Å
  HDU  5  B_IVAR         – 2-D float32, inverse variance
  HDU  6  B_MASK         – 2-D uint32, bitmask (0 = good)
  HDU  7  B_RESOLUTION   – 3-D float32 [n_targets × ndiag × n_wave]
  HDU  8  R_WAVELENGTH   – red arm  (5760–7620 Å)
  HDU  9  R_FLUX         / R_IVAR / R_MASK / R_RESOLUTION
  HDU 13  Z_WAVELENGTH   – near-IR arm  (7520–9824 Å)
  HDU 14  Z_FLUX         / Z_IVAR / Z_MASK / Z_RESOLUTION
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from astropy.io import fits
from astropy.table import Table, join

matplotlib.rcParams.update(
    {
        "figure.dpi": 130,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    }
)

# ── colour palette per band ─────────────────────────────────────────────────
BAND_COLOUR = {"B": "#2196F3", "R": "#4CAF50", "Z": "#FF5722"}
SPECTYPE_COLOUR = {"GALAXY": "#2196F3", "QSO": "#FF9800", "STAR": "#9C27B0"}

DEFAULT_COADD = Path("./desi_dr1_data/spectro/redux/iron/healpix/main/dark/230/23040/coadd-main-dark-23040.fits")
DEFAULT_REDROCK = Path("./desi_dr1_data/spectro/redux/iron/healpix/main/dark/230/23040/redrock-main-dark-23040.fits")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _median_sn(flux: np.ndarray, ivar: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Median S/N per target across unmasked pixels."""
    good = (mask == 0) & (ivar > 0)
    sn = np.where(good, np.abs(flux) * np.sqrt(np.where(ivar > 0, ivar, 0)), np.nan)
    with np.errstate(all="ignore"):
        return np.nanmedian(sn, axis=1)


def _stitch_brz(
    b_wave, b_flux, b_ivar, b_mask,
    r_wave, r_flux, r_ivar, r_mask,
    z_wave, z_flux, z_ivar, z_mask,
    idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (wave, flux, ivar) for a single target by concatenating B, R, Z."""
    parts_w, parts_f, parts_iv = [], [], []
    for wave, flux_2d, ivar_2d, mask_2d in (
        (b_wave, b_flux, b_ivar, b_mask),
        (r_wave, r_flux, r_ivar, r_mask),
        (z_wave, z_flux, z_ivar, z_mask),
    ):
        f = flux_2d[idx].copy()
        iv = ivar_2d[idx].copy()
        mk = mask_2d[idx]
        # zero out masked pixels for display
        f[mk != 0] = np.nan
        iv[mk != 0] = 0.0
        parts_w.append(wave)
        parts_f.append(f)
        parts_iv.append(iv)
    return (
        np.concatenate(parts_w),
        np.concatenate(parts_f),
        np.concatenate(parts_iv),
    )


def smooth_flux(flux: np.ndarray, window: int = 5) -> np.ndarray:
    """Simple boxcar smoothing, ignoring NaNs."""
    kernel = np.ones(window) / window
    smoothed = np.full_like(flux, np.nan)
    valid = ~np.isnan(flux)
    if valid.sum() > window:
        tmp = flux.copy()
        tmp[~valid] = 0.0
        smoothed = np.convolve(tmp, kernel, mode="same")
        edge = window // 2
        smoothed[:edge] = np.nan
        smoothed[-edge:] = np.nan
    return smoothed


# ─────────────────────────────────────────────────────────────────────────────
# Core: load a coadd + optional redrock file
# ─────────────────────────────────────────────────────────────────────────────

class DESISpectraFile:
    """Wrapper around a single DR1 coadd FITS file."""

    def __init__(self, coadd_path: Path, redrock_path: Path | None = None):
        self.coadd_path = coadd_path
        self.redrock_path = redrock_path
        self._load()

    def _load(self) -> None:
        with fits.open(self.coadd_path, memmap=True) as hdul:
            self._print_header(hdul)
            self.fibermap = Table(hdul["FIBERMAP"].data)
            self.b_wave = hdul["B_WAVELENGTH"].data.astype(np.float64)
            self.b_flux = hdul["B_FLUX"].data.astype(np.float64)
            self.b_ivar = hdul["B_IVAR"].data.astype(np.float64)
            self.b_mask = hdul["B_MASK"].data
            self.r_wave = hdul["R_WAVELENGTH"].data.astype(np.float64)
            self.r_flux = hdul["R_FLUX"].data.astype(np.float64)
            self.r_ivar = hdul["R_IVAR"].data.astype(np.float64)
            self.r_mask = hdul["R_MASK"].data
            self.z_wave = hdul["Z_WAVELENGTH"].data.astype(np.float64)
            self.z_flux = hdul["Z_FLUX"].data.astype(np.float64)
            self.z_ivar = hdul["Z_IVAR"].data.astype(np.float64)
            self.z_mask = hdul["Z_MASK"].data

        self.n_targets = len(self.fibermap)
        self.b_sn = _median_sn(self.b_flux, self.b_ivar, self.b_mask)
        self.r_sn = _median_sn(self.r_flux, self.r_ivar, self.r_mask)
        self.z_sn = _median_sn(self.z_flux, self.z_ivar, self.z_mask)

        self.redrock: Table | None = None
        if self.redrock_path is not None and self.redrock_path.exists():
            with fits.open(self.redrock_path) as hdul:
                self.redrock = Table(hdul["REDSHIFTS"].data)
        elif self.redrock_path is not None:
            print(f"  [warn] redrock file not found: {self.redrock_path}")

    @staticmethod
    def _print_header(hdul: fits.HDUList) -> None:
        print("\n" + "─" * 70)
        print("FITS data model")
        print("─" * 70)
        print(f"{'Ext':>4}  {'Type':<18} {'Name':<22} {'Shape'}")
        print("─" * 70)
        for i, hdu in enumerate(hdul):
            shape = ""
            if hasattr(hdu, "data") and hdu.data is not None:
                if hasattr(hdu.data, "shape"):
                    shape = str(hdu.data.shape)
                elif hasattr(hdu.data, "dtype"):
                    shape = f"({len(hdu.data)} rows)"
            name = hdu.name or ""
            print(f"{i:>4}  {type(hdu).__name__:<18} {name:<22} {shape}")
        print("─" * 70)

    # ── per-target spectrum ──────────────────────────────────────────────────

    def get_spectrum(self, idx: int):
        return _stitch_brz(
            self.b_wave, self.b_flux, self.b_ivar, self.b_mask,
            self.r_wave, self.r_flux, self.r_ivar, self.r_mask,
            self.z_wave, self.z_flux, self.z_ivar, self.z_mask,
            idx,
        )

    # ── redrock info for index ───────────────────────────────────────────────

    def get_redrock_row(self, idx: int):
        if self.redrock is None:
            return None
        tid = self.fibermap["TARGETID"][idx]
        mask = self.redrock["TARGETID"] == tid
        if not np.any(mask):
            return None
        return self.redrock[mask][0]

    # ── galaxy mask ─────────────────────────────────────────────────────────

    def galaxy_indices(self) -> np.ndarray:
        if self.redrock is None:
            return np.arange(self.n_targets)
        fm_tids = self.fibermap["TARGETID"]
        rr_tids = self.redrock["TARGETID"]
        rr_dict = {tid: i for i, tid in enumerate(rr_tids)}
        gal_idx = []
        for i, tid in enumerate(fm_tids):
            rr_i = rr_dict.get(int(tid))
            if rr_i is None:
                continue
            row = self.redrock[rr_i]
            if row["SPECTYPE"].strip() == "GALAXY" and row["ZWARN"] == 0:
                gal_idx.append(i)
        return np.array(gal_idx, dtype=int)


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostic prints
# ─────────────────────────────────────────────────────────────────────────────

def print_fibermap_summary(sf: DESISpectraFile) -> None:
    print("\n" + "─" * 70)
    print(f"Fibermap  ({sf.n_targets} targets)")
    print("─" * 70)
    print(f"  Columns : {sf.fibermap.colnames}")
    for col in ("TARGETID", "TARGET_RA", "TARGET_DEC", "FIBER"):
        if col in sf.fibermap.colnames:
            vals = sf.fibermap[col]
            print(f"  {col:15s}: min={np.nanmin(vals):.4g}  max={np.nanmax(vals):.4g}")

    print(f"\n  Wavelength ranges:")
    print(f"    B-arm : {sf.b_wave[0]:.1f} – {sf.b_wave[-1]:.1f} Å  ({len(sf.b_wave)} pix)")
    print(f"    R-arm : {sf.r_wave[0]:.1f} – {sf.r_wave[-1]:.1f} Å  ({len(sf.r_wave)} pix)")
    print(f"    Z-arm : {sf.z_wave[0]:.1f} – {sf.z_wave[-1]:.1f} Å  ({len(sf.z_wave)} pix)")


def print_sn_summary(sf: DESISpectraFile) -> None:
    print("\n" + "─" * 70)
    print("Signal-to-Noise summary  (median S/N per target, per arm)")
    print("─" * 70)
    for label, sn in (("B-arm", sf.b_sn), ("R-arm", sf.r_sn), ("Z-arm", sf.z_sn)):
        good = sn[np.isfinite(sn)]
        if len(good):
            print(
                f"  {label}: median={np.median(good):.2f}  "
                f"p16={np.percentile(good,16):.2f}  "
                f"p84={np.percentile(good,84):.2f}  "
                f"max={np.max(good):.2f}"
            )


def print_redrock_summary(sf: DESISpectraFile) -> None:
    if sf.redrock is None:
        return
    print("\n" + "─" * 70)
    print(f"Redrock  ({len(sf.redrock)} entries)")
    print("─" * 70)
    print(f"  Columns: {sf.redrock.colnames}")
    for stype in ("GALAXY", "QSO", "STAR"):
        mask = np.char.strip(sf.redrock["SPECTYPE"].astype(str)) == stype
        n = int(mask.sum())
        if n:
            z = sf.redrock["Z"][mask & (sf.redrock["ZWARN"] == 0)]
            print(
                f"  {stype:<8}: {n:5d} targets  "
                + (f"z median={np.median(z):.3f}  range=[{z.min():.3f},{z.max():.3f}]" if len(z) else "")
            )
    zwarn_bad = (sf.redrock["ZWARN"] != 0).sum()
    print(f"  ZWARN≠0 (unreliable fits): {zwarn_bad} / {len(sf.redrock)}")


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_single_spectrum(sf: DESISpectraFile, idx: int, title_extra: str = "") -> None:
    wave, flux, ivar = sf.get_spectrum(idx)
    rr = sf.get_redrock_row(idx)

    fig, ax = plt.subplots(figsize=(12, 4))

    # per-arm shading
    for arm, w0, w1, colour in (
        ("B", sf.b_wave[0], sf.b_wave[-1], BAND_COLOUR["B"]),
        ("R", sf.r_wave[0], sf.r_wave[-1], BAND_COLOUR["R"]),
        ("Z", sf.z_wave[0], sf.z_wave[-1], BAND_COLOUR["Z"]),
    ):
        ax.axvspan(w0, w1, alpha=0.07, color=colour, label=f"{arm}-arm")

    noise = np.where(ivar > 0, 1.0 / np.sqrt(ivar), np.nan)
    ax.fill_between(wave, -noise, noise, color="gray", alpha=0.25, label="±1σ noise")
    ax.plot(wave, flux, lw=0.6, color="k", alpha=0.7, label="flux (raw)")
    ax.plot(wave, smooth_flux(flux, 7), lw=1.2, color="#E53935", label="flux (smooth×7)")

    if rr is not None:
        z = float(rr["Z"])
        stype = str(rr["SPECTYPE"]).strip()
        zwarn = int(rr["ZWARN"])
        title = f"TARGETID {sf.fibermap['TARGETID'][idx]}  |  {stype}  z={z:.4f}  ZWARN={zwarn}"
        # mark common emission/absorption lines
        LINES = {
            "Lyα": 1216, "CIV": 1549, "CIII]": 1909,
            "[OII]": 3727, "Hβ": 4861, "[OIII]": 5007,
            "Hα": 6563, "[NII]": 6583, "[SII]": 6717,
            "CaK": 3933, "CaH": 3968, "MgII": 2798,
        }
        ylims = np.nanpercentile(flux[np.isfinite(flux)], [1, 99]) if np.any(np.isfinite(flux)) else (-1, 1)
        for name, lam_rest in LINES.items():
            lam_obs = lam_rest * (1 + z)
            if wave[0] < lam_obs < wave[-1]:
                ax.axvline(lam_obs, color="purple", lw=0.8, alpha=0.6, ls="--")
                ax.text(lam_obs + 5, ylims[1] * 0.85, name, fontsize=6, color="purple", rotation=90, va="top")
    else:
        title = f"TARGETID {sf.fibermap['TARGETID'][idx]}"

    ax.set_xlabel("Wavelength [Å]")
    ax.set_ylabel("Flux [10⁻¹⁷ erg/s/cm²/Å]")
    ax.set_title(title + (f"  {title_extra}" if title_extra else ""), fontsize=9)
    ax.legend(fontsize=7, ncol=4, loc="upper right")
    ax.set_xlim(wave[0], wave[-1])

    ydata = flux[np.isfinite(flux)]
    if len(ydata):
        lo, hi = np.percentile(ydata, [1, 99])
        span = hi - lo
        ax.set_ylim(lo - 0.3 * span, hi + 0.5 * span)

    fig.tight_layout()
    plt.show()


def plot_galaxy_grid(sf: DESISpectraFile, n: int = 9) -> None:
    gal_idx = sf.galaxy_indices()
    if len(gal_idx) == 0:
        print("  No confirmed galaxies found (missing redrock or all ZWARN≠0).")
        return

    rng = np.random.default_rng(42)
    chosen = rng.choice(gal_idx, size=min(n, len(gal_idx)), replace=False)
    chosen = np.sort(chosen)

    ncols = 3
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 2.8))
    axes = np.atleast_2d(axes).flatten()

    for ax_idx, tgt_idx in enumerate(chosen):
        ax = axes[ax_idx]
        wave, flux, ivar = sf.get_spectrum(tgt_idx)
        rr = sf.get_redrock_row(tgt_idx)

        ax.plot(wave, flux, lw=0.5, color="k", alpha=0.6)
        ax.plot(wave, smooth_flux(flux, 7), lw=1.0, color="#E53935")

        if rr is not None:
            z = float(rr["Z"])
            ax.set_title(f"z={z:.3f}  ZWARN={int(rr['ZWARN'])}", fontsize=8)
        else:
            ax.set_title(f"idx={tgt_idx}", fontsize=8)

        noise = np.where(ivar > 0, 1.0 / np.sqrt(ivar), np.nan)
        ax.fill_between(wave, -noise, noise, color="gray", alpha=0.2)
        ax.set_xlim(wave[0], wave[-1])
        ydata = flux[np.isfinite(flux)]
        if len(ydata):
            lo, hi = np.percentile(ydata, [2, 98])
            span = hi - lo
            ax.set_ylim(lo - 0.2 * span, hi + 0.4 * span)
        ax.set_xlabel("Å", fontsize=7)
        ax.set_ylabel("f_λ", fontsize=7)
        ax.tick_params(labelsize=7)

    for ax in axes[len(chosen):]:
        ax.set_visible(False)

    fig.suptitle(f"Random Galaxy Spectra — {sf.coadd_path.name}", fontsize=10, y=1.01)
    fig.tight_layout()
    plt.show()


def plot_redshift_histogram(sf: DESISpectraFile) -> None:
    if sf.redrock is None:
        print("  Skipping redshift histogram: no redrock file loaded.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    for stype, colour in SPECTYPE_COLOUR.items():
        mask = (
            np.char.strip(sf.redrock["SPECTYPE"].astype(str)) == stype
        ) & (sf.redrock["ZWARN"] == 0)
        z = sf.redrock["Z"][mask]
        if len(z):
            bins = np.linspace(0, max(3.5, float(z.max()) * 1.05), 60)
            ax.hist(z, bins=bins, color=colour, alpha=0.6, label=f"{stype} (n={len(z)})")
    ax.set_xlabel("Redshift z")
    ax.set_ylabel("Count")
    ax.set_title("Redshift distribution (ZWARN=0)")
    ax.legend(fontsize=8)

    ax2 = axes[1]
    gal_mask = (
        np.char.strip(sf.redrock["SPECTYPE"].astype(str)) == "GALAXY"
    ) & (sf.redrock["ZWARN"] == 0)
    z_gal = sf.redrock["Z"][gal_mask].astype(float)
    if len(z_gal):
        ax2.hist(z_gal, bins=60, color=SPECTYPE_COLOUR["GALAXY"], alpha=0.7)
        ax2.axvline(np.median(z_gal), color="k", ls="--", lw=1.5, label=f"median z={np.median(z_gal):.3f}")
        ax2.legend(fontsize=8)
    ax2.set_xlabel("Redshift z")
    ax2.set_ylabel("Count")
    ax2.set_title("Galaxy redshifts")

    fig.suptitle(f"Redshift Distribution — {sf.coadd_path.name}", fontsize=10)
    fig.tight_layout()
    plt.show()


def plot_sn_vs_redshift(sf: DESISpectraFile) -> None:
    if sf.redrock is None:
        print("  Skipping S/N vs z: no redrock file loaded.")
        return

    tid_to_idx = {int(tid): i for i, tid in enumerate(sf.fibermap["TARGETID"])}

    fig, ax = plt.subplots(figsize=(9, 5))
    for stype, colour in SPECTYPE_COLOUR.items():
        mask = np.char.strip(sf.redrock["SPECTYPE"].astype(str)) == stype
        rows = sf.redrock[mask]
        z_arr, sn_arr = [], []
        for row in rows:
            i = tid_to_idx.get(int(row["TARGETID"]))
            if i is None:
                continue
            sn = float(np.nanmean([sf.b_sn[i], sf.r_sn[i], sf.z_sn[i]]))
            if np.isfinite(sn):
                z_arr.append(float(row["Z"]))
                sn_arr.append(sn)
        if z_arr:
            ax.scatter(z_arr, sn_arr, s=4, alpha=0.4, color=colour, label=f"{stype} (n={len(z_arr)})")

    ax.set_xlabel("Redshift z")
    ax.set_ylabel("Mean S/N (B+R+Z)")
    ax.set_yscale("log")
    ax.set_title(f"S/N vs Redshift — {sf.coadd_path.name}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_wavelength_coverage(sf: DESISpectraFile) -> None:
    fig, ax = plt.subplots(figsize=(10, 3))
    for arm, wave, colour in (
        ("B-arm", sf.b_wave, BAND_COLOUR["B"]),
        ("R-arm", sf.r_wave, BAND_COLOUR["R"]),
        ("Z-arm", sf.z_wave, BAND_COLOUR["Z"]),
    ):
        median_flux = np.nanmedian(np.where(
            (sf.b_mask if arm == "B-arm" else (sf.r_mask if arm == "R-arm" else sf.z_mask)) == 0,
            (sf.b_flux if arm == "B-arm" else (sf.r_flux if arm == "R-arm" else sf.z_flux)),
            np.nan,
        ), axis=0)
        ax.plot(wave, median_flux, lw=1.0, color=colour, label=arm)

    ax.set_xlabel("Wavelength [Å]")
    ax.set_ylabel("Median flux [10⁻¹⁷ erg/s/cm²/Å]")
    ax.set_title(f"Median stacked spectrum (all targets) — {sf.coadd_path.name}")
    ax.legend()
    fig.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Discovery helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_coadd_files(data_dir: Path) -> list[tuple[Path, Path | None]]:
    pairs = []
    for coadd in sorted(data_dir.rglob("coadd-*.fits")):
        rr = coadd.parent / coadd.name.replace("coadd-", "redrock-")
        pairs.append((coadd, rr if rr.exists() else None))
    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect DESI DR1 spectra files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--coadd",
        type=Path,
        default=None,
        help="Path to a specific coadd FITS file (overrides --data-dir scan)",
    )
    parser.add_argument(
        "--redrock",
        type=Path,
        default=None,
        help="Path to the matching redrock FITS file (auto-detected if not given)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./desi_dr1_data"),
        help="Root data directory to scan for coadd files (default: ./desi_dr1_data)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Inspect every coadd file found under --data-dir",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print FITS/fibermap/redrock summaries only, skip all plots",
    )
    parser.add_argument(
        "--plot-n",
        type=int,
        default=9,
        metavar="N",
        help="Number of random galaxy spectra to plot in the grid (default: 9)",
    )
    parser.add_argument(
        "--no-grid",
        action="store_true",
        help="Skip the galaxy spectrum grid plot",
    )

    args = parser.parse_args()

    if args.coadd is not None:
        # explicit file
        rr_path = args.redrock or (
            args.coadd.parent / args.coadd.name.replace("coadd-", "redrock-")
        )
        file_pairs = [(args.coadd, rr_path if rr_path.exists() else None)]
    elif args.all:
        file_pairs = find_coadd_files(args.data_dir)
        if not file_pairs:
            print(f"No coadd-*.fits files found under {args.data_dir}.")
            print("Run: python download_desi.py --healpix   to download data first.")
            sys.exit(1)
        print(f"Found {len(file_pairs)} coadd file(s).")
    else:
        # default single file
        rr_default = DEFAULT_REDROCK
        file_pairs = [(DEFAULT_COADD, rr_default if rr_default.exists() else None)]

    for coadd_path, rr_path in file_pairs:
        if not coadd_path.exists():
            print(f"\n[ERROR] File not found: {coadd_path}")
            print("Run:  python download_desi.py --healpix   to download spectra first.\n")
            continue

        print(f"\n{'═'*70}")
        print(f"Inspecting: {coadd_path}")
        if rr_path:
            print(f"  Redrock : {rr_path}")
        print(f"{'═'*70}")

        sf = DESISpectraFile(coadd_path, rr_path)
        print_fibermap_summary(sf)
        print_sn_summary(sf)
        print_redrock_summary(sf)

        if args.summary_only:
            continue

        # stacked median spectrum
        plot_wavelength_coverage(sf)

        # individual galaxy grid
        if not args.no_grid:
            plot_galaxy_grid(sf, n=args.plot_n)

        # single best-S/N galaxy
        gal_idx = sf.galaxy_indices()
        if len(gal_idx) > 0:
            best = gal_idx[np.argmax(sf.r_sn[gal_idx])]
            plot_single_spectrum(sf, best, title_extra="[highest R-arm S/N galaxy]")

        # redshift histogram
        plot_redshift_histogram(sf)

        # S/N vs redshift
        plot_sn_vs_redshift(sf)


if __name__ == "__main__":
    main()
