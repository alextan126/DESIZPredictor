# DESIZPredictor — Architecture Plan

## Project Goal

Build a **unimodal foundation model for DESI spectra** — not a redshift regressor.
The model ingests a raw DESI spectrum and learns to (a) reconstruct masked spectral
regions and (b) predict redshift `z`. The central technical contribution is a
redesigned redshift mechanism: instead of treating `z` like any other token (as
AION-1 does, seeing it unmasked ~99.6% of the time), we always mask `z` during
training so the encoder is forced to infer it from spectral context every step.
This keeps `z` inside the representation space rather than bolted on as a
downstream attachment.

---

## Data Shape

A DESI spectrum is a **~7,081-pixel flux vector** spanning 3,600–9,800 Å.
It arrives from three spectrograph arms stitched together:

| Arm | Wavelength range | Pixels (approx) |
|-----|-----------------|-----------------|
| B (blue) | 3,600–5,800 Å | ~2,400 |
| R (red) | 5,760–7,620 Å | ~2,100 |
| Z (near-IR) | 7,520–9,824 Å | ~2,600 |

Each pixel has a flux value, an inverse-variance (noise) weight, and a bitmask.
Stitching logic: `_stitch_brz` in [`inspect_spectra.py`](inspect_spectra.py).

Emission/absorption features visible in this range — Hα (6563 Å), Hβ (4861 Å),
[OIII] (4959/5007 Å), Ca H&K (~3945 Å), MgII (2798 Å redshifted into range),
Lyα (1216 Å redshifted in for high-z QSOs) — encode both chemistry and redshift.

---

## Architecture Mental Map

```mermaid
flowchart LR
    spectrum["DESI spectrum<br/>~7081 floats"] --> tokenizer["AION-1<br/>spectrum tokenizer<br/>(frozen)"]
  tokenizer --> tokens["~273 spectral<br/>tokens t1..t273"]
  redshift["redshift z"] --> zEmbed["z token tz<br/>(binned or scalar)"]
    tokens --> cache["Cached token dataset<br/>aion_desi_tokens.pt"]
    zEmbed --> cache
    cache --> masker["Masker:<br/>always mask tz,<br/>random 15% of t1..t273"]
    masker --> encoder["AION-base 300M<br/>encoder-decoder post-training"]
  encoder --> headSpec["Head A: predict<br/>masked spectral tokens<br/>(cross-entropy)"]
  encoder --> headZ["Head B: predict tz<br/>(cross-entropy over bins)"]
```

**Total loss:**  
`L = L_spectral_reconstruction + λ · L_z_token`

---

## Redshift Mechanism

### Approach B — Always-mask `z` (primary)

Every training example masks `tok_z` with 100% probability, regardless of
what fraction of spectral tokens are masked. The encoder has no shortcut: it
must recover `z` purely from the spectral context every step.

Contrast with AION-1: uniform random masking over all 274 positions means
`z` is masked only ~1/274 ≈ 0.4% of the time. The encoder never learns to
infer `z`; the authors admit this by training a separate downstream head on a
frozen encoder.

### Approach A — Joint MLP head (optional addition)

Attach a small MLP regressor to the encoder output that predicts `z`
continuously (MSE loss), trained jointly with masked-token prediction
(not after freezing). This shapes the representation space via the regression
gradient even when sampling is not token-based.

### Why this is principled

`z` is deterministic from the spectrum (in principle) — it is not just
correlated with it, it is derived from it. Encoding that asymmetry into the
masking strategy is a domain-motivated architectural choice, not a hack.

---

## Phased Roadmap

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Env hygiene — single `.venv`, clean `.gitignore` | done |
| 2 | This document | done |
| 3 | AION-1 tokenizer bootstrap — `aion_tokenizer_demo.py` verifies codec on real DESI FITS | done |
| 4 | `dataset.py` — shared `SpectraDataset` over many healpix files with redrock `z` labels | done |
| 5 | Download AION-base and pre-tokenize DESI spectra into `aion_desi_tokens.pt` | ready |
| 6 | `train_aion_posttrain.py` — post-train AION-base with always-mask-z and spectral masking | ready |
| 7 | Evaluation — held-out DESI spectra + out-of-distribution benchmark from instructor | pending |

The earlier from-scratch ~10M transformer baseline is removed from the main plan.
With limited compute and a short training window, post-training `aion-base` is the
doable path: the 300M model is larger per step but already knows DESI-like
spectra, so useful movement should take hundreds to a few thousand steps rather
than tens of thousands from scratch.

---

## Key External Resources

- AION-1 model (300M): [`polymathic-ai/aion-base`](https://huggingface.co/polymathic-ai/aion-base)
- AION-1 GitHub (tokenizer + codec): [PolymathicAI/AION](https://github.com/PolymathicAI/AION)
- Multimodal Universe DESI dataset: [`MultimodalUniverse/desi`](https://huggingface.co/datasets/MultimodalUniverse/desi)
- AION-1 Colab tutorial: [Tutorial.ipynb](https://colab.research.google.com/github/PolymathicAI/AION/blob/main/notebooks/Tutorial.ipynb)

---

## Files in this repo

| File | Purpose |
|------|---------|
| `download_desi.py` | Download DESI DR1 healpix coadd FITS files |
| `inspect_spectra.py` | Visualise and summarise downloaded spectra |
| `aion_tokenizer_demo.py` | Verify AION codec on one real DESI spectrum (Phase 3) |
| `desi_io.py` | Shared spectrum loader: `load_spectrum(path, idx)` (Phase 4) |
| `dataset.py` | `SpectraDataset` torch Dataset over coadd/redrock healpix files |
| `dataset_demo.py` | Dataset sanity check and DataLoader timing |
| `download_aion.py` | Download and verify `polymathic-ai/aion-base` + codecs |
| `tokenize_aion_cache.py` | Pre-tokenize spectra and redshifts to `aion_desi_tokens.pt` |
| `aion_posttrain_utils.py` | Shared masking, loss, metrics, and cached-token helpers |
| `posttrain_smoke.py` | One-batch forward/backward optimizer smoke test |
| `posttrain_check_zero_shot.py` | Baseline AION-base z prediction with `tok_z` always masked |
| `train_aion_posttrain.py` | AION-base post-training loop with always-mask-z |
