# DESIZPredictor

Tools for downloading DESI DR1 spectra and post-training AION-base on spectra-only
masked-token prediction with redshift always masked.

---

## Overview

[DESI (Dark Energy Spectroscopic Instrument)](https://www.desi.lbl.gov/) Data Release 1 (DR1)
is the largest spectroscopic survey ever published, containing redshifts and calibrated
B/R/Z spectra for **~18.7 million** unique astronomical targets.

All data are **public** and freely accessible at:


| Source | URL                                                                                                               |
| ------ | ----------------------------------------------------------------------------------------------------------------- |
| HTTP   | [https://data.desi.lbl.gov/public/dr1/](https://data.desi.lbl.gov/public/dr1/)                                    |
| AWS S3 | `s3://desidata/dr1/` (public, no credentials)                                                                     |
| Globus | [DESI Public Data collection](https://app.globus.org/file-manager?origin_id=6b4e1f6a-e600-11ed-9b9b-c9bb788c490e) |


---

## Methodology

This project uses `polymathic-ai/aion-base`, a pretrained AION-base model with
about 300M parameters, as the starting point rather than training a transformer
from scratch. DESI spectra and redshifts are first converted into AION tokens
with AION's pretrained tokenizer/codecs: each B/R/Z spectrum becomes
`tok_spectrum_desi`, and each redshift becomes `tok_z`.

Post-training then fine-tunes AION-base on the cached DESI tokens. During
training, `tok_z` is always masked from the input, while a random subset of
spectrum tokens(15%) is also masked. The model is optimized to reconstruct the
masked spectrum tokens and infer the hidden redshift token from spectral
context. At inference time, the trained checkpoint predicts `tok_z` from the
visible DESI spectrum tokens, and the token is decoded back to physical
redshift using AION's Z-codec bucket table.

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

## Trained model

The trained 5000-step AION DESI post-training checkpoint is stored outside Git
because the file is about 2.7 GB:

```text
aion_posttrain_step_005000.pt
```

Download the checkpoint from the project Google Drive link and place it at the
repository root with that exact filename before running inference. The code
expects:

```text
DESIZPredictor/aion_posttrain_step_005000.pt
```

Download the model at:
https://drive.google.com/drive/folders/1uNAanJW3OLxEhtTz4g8a1guR5iM-R2pz?usp=drive_link

Checkpoint metadata:


| Field                     | Value                 |
| ------------------------- | --------------------- |
| Training cache            | `aion_desi_tokens.pt` |
| Step                      | 5000                  |
| Batch size                | 72                    |
| Gradient accumulation     | 4                     |
| Effective batch size      | 288 spectra           |
| Learning rate             | `5e-5`                |
| Redshift loss weight      | `lambda_z=5.0`        |
| Spectrum mask probability | `0.15`                |


---

## Data Analysis

The 5000-step checkpoint was evaluated with `tok_z` always masked, so the model
must predict redshift from DESI spectrum tokens only. Lower MAE/RMSE/median
absolute error is better; token accuracy is exact agreement with the quantized
AION redshift token. Metrics below use AION's actual Z-codec bucket table
(`0..6` over 1024 buckets).


| Dataset             | Rows | MAE      | RMSE     | Median abs. error | Token accuracy | Plot                                 |
| ------------------- | ---- | -------- | -------- | ----------------- | -------------- | ------------------------------------ |
| `in_sample_all`     | 2247 | 0.004484 | 0.008886 | 0.002911          | 0.986259       | Not included                         |
| `out_of_sample_all` | 1580 | 0.005992 | 0.014769 | 0.002980          | 0.972433       | `pred_vs_actual_step_005000_oos.png` |


The out-of-sample figure below shows the corrected step-5000 evaluation. The
predictions closely follow the ideal diagonal after decoding redshift tokens.

![Out-of-sample predicted vs actual redshift at step 5000](./pred_vs_actual_step_005000_oos.png)

The exact 5000-step metrics are also saved in
`aion_posttrain_step_005000_analysis.csv`.

---

## Inference

Inference uses the same AION token cache format produced by
`tokenize_aion_cache.py`. For new DESI spectra, first download/tokenize them,
then run `predict_redshift.py` with the trained checkpoint.

```bash
# 1. Build or reuse a token cache from DESI spectra.
python tokenize_aion_cache.py --device auto --batch-size 16 --out aion_desi_tokens.pt

# 2. Predict redshift from cached spectrum tokens.
python predict_redshift.py \
  --device auto \
  --checkpoint aion_posttrain_step_005000.pt \
  --cache aion_desi_tokens.pt \
  --split all \
  --batch-size 16 \
  --out redshift_predictions.csv
```

For a quick smoke test, add `--max-batches 1`.

The output CSV contains:


| Column      | Meaning                                             |
| ----------- | --------------------------------------------------- |
| `targetid`  | DESI target identifier                              |
| `true_z`    | DESI/redrock reference redshift from the cache      |
| `pred_z`    | Predicted redshift decoded from AION's `tok_z` grid |
| `abs_error` | `abs(pred_z - true_z)`                              |


To reproduce the analysis plots and metrics for the trained checkpoint:

```bash
python posttrain_check_zero_shot.py \
  --device cuda \
  --checkpoint aion_posttrain_step_005000.pt \
  --cache aion_desi_tokens_oos.pt \
  --split all \
  --batch-size 16 \
  --plot pred_vs_actual_step_005000_oos.png
```

---

## Files


| File                                      | Description                                                           |
| ----------------------------------------- | --------------------------------------------------------------------- |
| `download_desi.py`                        | Downloads DESI DR1 data (catalog + per-healpix coadd spectra)         |
| `inspect_spectra.py`                      | Reads, summarises, and plots DESI spectra                             |
| `desi_io.py`                              | Shared B/R/Z spectrum stitcher                                        |
| `dataset.py`                              | Torch dataset over coadd/redrock healpix files                        |
| `download_aion.py`                        | Downloads/verifies `polymathic-ai/aion-base` and codecs               |
| `tokenize_aion_cache.py`                  | Caches frozen AION DESI spectrum + redshift tokens                    |
| `posttrain_check_zero_shot.py`            | Measures vanilla AION-base redshift prediction with `tok_z` masked    |
| `posttrain_smoke.py`                      | Runs one forward/backward post-training step                          |
| `train_aion_posttrain.py`                 | Post-trains AION-base with `tok_z` always masked                      |
| `predict_redshift.py`                     | Runs trained-checkpoint inference from cached AION DESI tokens        |
| `aion_posttrain_step_005000.pt`           | Trained 5000-step checkpoint, downloaded separately from Google Drive |
| `aion_posttrain_step_005000_analysis.csv` | Metrics from the 5000-step checkpoint analysis                        |
| `requirements.txt`                        | Python dependencies                                                   |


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