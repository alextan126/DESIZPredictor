# DESIZPredictor

Tools for downloading DESI DR1 spectra and post-training AION-base on spectra-only
masked-token prediction with redshift always masked.

---

## Overview

[DESI (Dark Energy Spectroscopic Instrument)](https://www.desi.lbl.gov/) Data Release 1 (DR1)
is the largest spectroscopic survey ever published, containing redshifts and calibrated
B/R/Z spectra for **~18.7 million** unique astronomical targets.

All data are **public** and freely accessible at:

| Source | URL |
|--------|-----|
| HTTP   | <https://data.desi.lbl.gov/public/dr1/> |
| AWS S3 | `s3://desidata/dr1/` (public, no credentials) |
| Globus | [DESI Public Data collection](https://app.globus.org/file-manager?origin_id=6b4e1f6a-e600-11ed-9b9b-c9bb788c490e) |

---

## Quick start

### Local Python

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download a small sample (~5 healpix pixels, ≈ 30–60 MB)
python download_desi.py --healpix

# 3. Inspect the spectra
python inspect_spectra.py

# 4. Build the DESI dataset index
python dataset_demo.py

# 5. Download AION-base and codecs
python download_aion.py

# 6. Pre-tokenize spectra for cheap post-training
python tokenize_aion_cache.py --batch-size 16

# 7. Check the baseline and one train step
python posttrain_check_zero_shot.py --batch-size 16
python posttrain_smoke.py --batch-size 2

# 8. Post-train on DGX Spark / CUDA
python train_aion_posttrain.py --batch-size 8 --grad-accum 4 --max-steps 1000
```

### Docker / NGC Blackwell

Use this path on Blackwell when a local venv is fragile. The NGC PyTorch image
already includes a CUDA-enabled PyTorch build, so the Dockerfile deliberately
does not reinstall `torch` or `numpy`.

```bash
# If the NGC image pull asks for credentials:
docker login nvcr.io
# username: $oauthtoken
# password: <your NGC API key>

# Build the project image
docker build -t desiz-aion-train .

# Start an interactive container
docker run --rm -it --gpus all --ipc=host \
  -v "$PWD":/workspace -w /workspace \
  -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
  desiz-aion-train

# Inside the container, verify CUDA
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"

# Inside the container, run the pipeline
python download_aion.py --device cuda
python tokenize_aion_cache.py --device cuda --batch-size 16
python posttrain_check_zero_shot.py --device cuda --batch-size 16
python posttrain_smoke.py --device cuda --batch-size 2
python train_aion_posttrain.py --device cuda --batch-size 8 --grad-accum 4 --max-steps 1000
```

---

## Files

| File | Description |
|------|-------------|
| `download_desi.py` | Downloads DESI DR1 data (catalog + per-healpix coadd spectra) |
| `inspect_spectra.py` | Reads, summarises, and plots DESI spectra |
| `desi_io.py` | Shared B/R/Z spectrum stitcher |
| `dataset.py` | Torch dataset over coadd/redrock healpix files |
| `download_aion.py` | Downloads/verifies `polymathic-ai/aion-base` and codecs |
| `tokenize_aion_cache.py` | Caches frozen AION DESI spectrum + redshift tokens |
| `posttrain_check_zero_shot.py` | Measures vanilla AION-base redshift prediction with `tok_z` masked |
| `posttrain_smoke.py` | Runs one forward/backward post-training step |
| `train_aion_posttrain.py` | Post-trains AION-base with `tok_z` always masked |
| `requirements.txt` | Python dependencies |

---

## download_desi.py

```

---

## AION-base post-training

The training path is post-training `polymathic-ai/aion-base` rather than
training a small transformer from scratch. The frozen AION codec turns each DESI
spectrum into 273 tokens and the redshift into one `tok_z` token. During
post-training, `tok_z` is always hidden from the encoder, while a random 15% of
spectral tokens are hidden, so the model must infer redshift from spectral
context every step.

`tok_z` in AION-base is quantized on `[0, 1]`, so `SpectraDataset` and
`tokenize_aion_cache.py` default to `--z-max 1.0`. Raise that only if you also
change the redshift tokenization strategy.
Usage: python download_desi.py [options]

  --healpix           Download default 5-pixel sample (coadd + redrock, ≈50 MB)
  --n-healpix N       Download N additional main/dark pixels
  --catalog           Download full redshift catalog zall-pix-iron.fits (20.8 GB)
  --filetypes ...     Which file types to fetch: coadd redrock emline (default: coadd redrock)
  --base-dir DIR      Local storage root (default: ./desi_dr1_data)
  --overwrite         Force re-download of existing files
  --list-healpix      Print the pixel list and exit
```

### Example: download 20 healpix pixels

```bash
python download_desi.py --healpix --n-healpix 15
```

### Example: download the full 20.8 GB redshift catalog

```bash
python download_desi.py --catalog
```

---

## inspect_spectra.py

```
Usage: python inspect_spectra.py [options]

  --coadd FILE        Inspect a specific coadd FITS file
  --data-dir DIR      Root directory to scan (default: ./desi_dr1_data)
  --all               Inspect every coadd file found under --data-dir
  --summary-only      Print text summaries only, skip plots
  --plot-n N          Number of random galaxy spectra in the grid (default: 9)
  --no-grid           Skip the galaxy spectrum grid
```

### What it shows

1. **FITS data model** — all extensions with shapes and types  
2. **Fibermap** — per-target columns (TARGETID, RA, DEC, FIBER, …)  
3. **S/N summary** — median / 16th / 84th percentile S/N per arm  
4. **Redrock summary** — GALAXY / QSO / STAR counts, ZWARN flags  
5. **Median stacked spectrum** — all three arms overlaid  
6. **Galaxy spectrum grid** — N random GALAXY targets  
7. **Best-S/N galaxy** — single spectrum with emission-line markers  
8. **Redshift histogram** — per spectral type + galaxy-only zoom  
9. **S/N vs redshift** scatter coloured by SPECTYPE  

---

## FITS structure of a coadd file

```
HDU  0  PRIMARY        – empty header
HDU  1  FIBERMAP       – one row per target (TARGETID, RA, DEC, …)
HDU  2  EXP_FIBERMAP   – one row per exposure
HDU  3  B_WAVELENGTH   – 1-D float32  3600–5800 Å
HDU  4  B_FLUX         – 2-D [n_tgt × n_wave]  10⁻¹⁷ erg/s/cm²/Å
HDU  5  B_IVAR         – inverse variance
HDU  6  B_MASK         – bitmask (0 = good pixel)
HDU  7  B_RESOLUTION   – 3-D resolution matrix
HDU  8  R_WAVELENGTH   – 1-D float32  5760–7620 Å
     …  R_FLUX / R_IVAR / R_MASK / R_RESOLUTION
HDU 13  Z_WAVELENGTH   – 1-D float32  7520–9824 Å
     …  Z_FLUX / Z_IVAR / Z_MASK / Z_RESOLUTION
```

---

## Data citation

DESI data are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).  
See the [DESI acknowledgment page](https://data.desi.lbl.gov/acknowledgments/) for required citation text.
