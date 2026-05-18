#!/usr/bin/env python3
"""
download_desi.py  –  Download DESI DR1 spectra / galaxy catalog data.

The DESI Data Release 1 (DR1) contains ~18.7 million spectra (~13 M galaxies).
All data are publicly available at:
  https://data.desi.lbl.gov/public/dr1/     (HTTP)
  s3://desidata/dr1/                          (AWS S3, public, no credentials)

What this script downloads
--------------------------
  --catalog   : zall-pix-iron.fits (20.8 GB) — redshifts + classifications for
                every target; the "20M" master table.
  --healpix   : coadded spectra + redshift fits for one or more HEALPix pixels
                (nside=64, nested scheme). Default: healpix 23040
                (main/dark program, a typical galaxy-rich region).
  --n-healpix : number of healpix pixels to download beyond the default sample.

Spectra file layout per HEALPix
---------------------------------
  spectro/redux/iron/healpix/<survey>/<program>/<hpixgroup>/<healpix>/
      coadd-<survey>-<program>-<healpix>.fits   – B/R/Z spectra + FIBERMAP
      redrock-<survey>-<program>-<healpix>.fits – redshift fits
      emline-<survey>-<program>-<healpix>.fits  – emission-line measurements

FITS extensions in coadd file
------------------------------
  FIBERMAP       – per-target metadata (TARGETID, RA, DEC, …)
  EXP_FIBERMAP   – per-exposure metadata
  B_WAVELENGTH   – blue-arm wavelength grid  (3600–5800 Å)
  B_FLUX         – blue-arm flux array  [n_targets × n_wave], 10⁻¹⁷ erg/s/cm²/Å
  B_IVAR         – blue-arm inverse variance
  B_MASK         – blue-arm bitmask
  B_RESOLUTION   – blue-arm resolution matrix
  R_WAVELENGTH   – red-arm  (5760–7620 Å)
  R_FLUX         / R_IVAR / R_MASK / R_RESOLUTION
  Z_WAVELENGTH   – near-IR arm  (7520–9824 Å)
  Z_FLUX         / Z_IVAR / Z_MASK / Z_RESOLUTION
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin

import requests
from tqdm import tqdm

# ── public DR1 base URL ──────────────────────────────────────────────────────
BASE_URL = "https://data.desi.lbl.gov/public/dr1/"
ZCATALOG_PATH = "spectro/redux/iron/zcatalog/v1/zall-pix-iron.fits"

# A representative set of main/dark healpix pixels (nside=64, nested).
# Each file is ~2-10 MB and contains ~500-2000 galaxy spectra.
SAMPLE_HEALPIX = [
    ("main", "dark", 23040),
    ("main", "dark", 23041),
    ("main", "dark", 23042),
    ("main", "bright", 23040),
    ("main", "bright", 23041),
]


def sizeof_fmt(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024.0:
            return f"{num:3.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} PB"


DownloadStatus = Literal["downloaded", "exists", "missing", "error"]


def download_file(url: str, dest: Path, overwrite: bool = False) -> DownloadStatus:
    """Stream-download *url* to *dest*, showing a tqdm progress bar.

    Returns a status string so large batch downloads can skip missing HEALPix
    observations without treating them as failures.
    """
    if dest.exists() and not overwrite:
        print(f"  [skip] {dest.name} already exists.")
        return "exists"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")

    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with (
                open(tmp, "wb") as fh,
                tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=dest.name,
                    leave=True,
                ) as bar,
            ):
                for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB chunks
                    fh.write(chunk)
                    bar.update(len(chunk))
        tmp.rename(dest)
        return "downloaded"
    except requests.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else None
        if status_code == 404:
            print(f"  [skip] no DR1 observation file at {url}")
            tmp.unlink(missing_ok=True)
            return "missing"

        print(f"  [ERROR] HTTP {status_code} for {url}", file=sys.stderr)
        tmp.unlink(missing_ok=True)
        return "error"
    except Exception as exc:
        print(f"  [ERROR] {exc}", file=sys.stderr)
        tmp.unlink(missing_ok=True)
        return "error"


def healpix_url(survey: str, program: str, healpix: int, filetype: str) -> str:
    """Build the DR1 URL for a single healpix spectra file."""
    hpixgroup = healpix // 100
    fname = f"{filetype}-{survey}-{program}-{healpix}.fits"
    path = f"spectro/redux/iron/healpix/{survey}/{program}/{hpixgroup}/{healpix}/{fname}"
    return urljoin(BASE_URL, path)


def healpix_local_path(
    base_dir: Path, survey: str, program: str, healpix: int, filetype: str
) -> Path:
    hpixgroup = healpix // 100
    fname = f"{filetype}-{survey}-{program}-{healpix}.fits"
    return base_dir / "spectro/redux/iron/healpix" / survey / program / str(hpixgroup) / str(healpix) / fname


def download_catalog(base_dir: Path, overwrite: bool) -> None:
    url = urljoin(BASE_URL, ZCATALOG_PATH)
    dest = base_dir / ZCATALOG_PATH
    print(f"\n{'='*70}")
    print("Downloading master redshift catalog (~20.8 GB)")
    print(f"  URL : {url}")
    print(f"  dest: {dest}")
    print("  NOTE: This is a large file — ensure you have ~21 GB free.")
    print(f"{'='*70}\n")
    time.sleep(1)
    download_file(url, dest, overwrite=overwrite)


def download_healpix_set(
    base_dir: Path,
    healpix_list: list[tuple[str, str, int]],
    filetypes: list[str],
    overwrite: bool,
) -> None:
    print(f"\n{'='*70}")
    print(f"Downloading {len(healpix_list)} HEALPix pixel(s), files: {filetypes}")
    print(f"{'='*70}\n")

    counts = {"downloaded": 0, "exists": 0, "missing": 0, "error": 0}
    skipped_pixels = 0

    for survey, program, hpix in healpix_list:
        for ftype in filetypes:
            url = healpix_url(survey, program, hpix, ftype)
            dest = healpix_local_path(base_dir, survey, program, hpix, ftype)
            print(f"  survey={survey} program={program} healpix={hpix} type={ftype}")
            status = download_file(url, dest, overwrite=overwrite)
            counts[status] += 1

            if status == "missing":
                skipped_pixels += 1
                remaining = len(filetypes) - filetypes.index(ftype) - 1
                if remaining:
                    print(
                        f"  [skip] healpix {hpix} has no {survey}/{program} observation; "
                        f"skipping {remaining} remaining file(s)."
                    )
                break

    print("\nHEALPix download summary:")
    print(f"  downloaded files      : {counts['downloaded']}")
    print(f"  already existed       : {counts['exists']}")
    print(f"  missing 404 files     : {counts['missing']}")
    print(f"  skipped HEALPix pixels: {skipped_pixels}")
    print(f"  errors                : {counts['error']}")


def list_available_healpix(n: int = 10) -> list[tuple[str, str, int]]:
    """Return n additional main/dark healpix pixels beyond the defaults."""
    pixels = []
    base = 23000
    idx = 0
    while len(pixels) < n:
        candidate = base + idx
        if not any(candidate == hp for _, _, hp in SAMPLE_HEALPIX):
            pixels.append(("main", "dark", candidate))
        idx += 1
    return pixels


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download DESI DR1 public spectra data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--base-dir",
        default="./desi_dr1_data",
        help="Local root directory to store downloaded files (default: ./desi_dr1_data)",
    )
    parser.add_argument(
        "--catalog",
        action="store_true",
        help="Download the full redshift catalog zall-pix-iron.fits (~20.8 GB)",
    )
    parser.add_argument(
        "--healpix",
        action="store_true",
        help="Download coadded spectra for the default sample HEALPix pixels",
    )
    parser.add_argument(
        "--n-healpix",
        type=int,
        default=0,
        metavar="N",
        help="Download N additional main/dark healpix pixels (default: 0)",
    )
    parser.add_argument(
        "--filetypes",
        nargs="+",
        default=["coadd", "redrock"],
        choices=["coadd", "redrock", "emline"],
        help="Which per-healpix file types to download (default: coadd redrock)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download even if the local file already exists",
    )
    parser.add_argument(
        "--list-healpix",
        action="store_true",
        help="Print the default healpix download list and exit",
    )

    args = parser.parse_args()
    base_dir = Path(args.base_dir).expanduser().resolve()

    if args.list_healpix:
        extra = list_available_healpix(args.n_healpix)
        all_hp = SAMPLE_HEALPIX + extra
        print("HEALPix pixels that would be downloaded:")
        for survey, program, hpix in all_hp:
            print(f"  survey={survey}  program={program}  healpix={hpix}")
        return

    if not args.catalog and not args.healpix and args.n_healpix == 0:
        parser.print_help()
        print(
            "\nNo action specified. Common usage examples:\n"
            "  # Download default sample (~5 healpix pixels, ~30-60 MB total):\n"
            "  python download_desi.py --healpix\n\n"
            "  # Download 20 healpix pixels:\n"
            "  python download_desi.py --healpix --n-healpix 15\n\n"
            "  # Download full redshift catalog (20.8 GB):\n"
            "  python download_desi.py --catalog\n\n"
            "  # Download catalog + sample spectra:\n"
            "  python download_desi.py --catalog --healpix\n"
        )
        sys.exit(0)

    print(f"\nDESI DR1 Downloader")
    print(f"  Base dir : {base_dir}")
    print(f"  Base URL : {BASE_URL}")

    base_dir.mkdir(parents=True, exist_ok=True)

    if args.catalog:
        download_catalog(base_dir, args.overwrite)

    if args.healpix or args.n_healpix > 0:
        extra = list_available_healpix(args.n_healpix)
        hp_list = (SAMPLE_HEALPIX if args.healpix else []) + extra
        download_healpix_set(base_dir, hp_list, args.filetypes, args.overwrite)

    print("\nDone.")
    print(f"Data saved under: {base_dir}")
    print("Run inspect_spectra.py to explore the downloaded files.")


if __name__ == "__main__":
    main()
