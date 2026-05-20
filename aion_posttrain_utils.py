"""Shared helpers for AION-base DESI post-training."""

from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

SPEC_KEY = "tok_spectrum_desi"
Z_KEY = "tok_z"
MODEL_NAME = "polymathic-ai/aion-base"
N_SPEC_TOKENS = 273
Z_VOCAB_SIZE = 1024


def select_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_context(device: torch.device, enabled: bool = True):
    if not enabled:
        return nullcontext()
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def load_aion_base(device: torch.device, train: bool = False):
    from aion import AION

    model = AION.from_pretrained(MODEL_NAME)
    model.to(device)
    model.train(train)
    return model


class CachedTokenDataset(Dataset):
    """Dataset backed by tensors produced by tokenize_aion_cache.py."""

    def __init__(
        self,
        cache_path: str | Path,
        split: str = "train",
        val_fraction: float = 0.1,
        seed: int = 13,
    ) -> None:
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.cache_path = Path(cache_path)
        self.spec_tokens = cache[SPEC_KEY].long()
        self.z_tokens = cache[Z_KEY].long()
        self.z = cache["z"].float()
        self.targetid = cache["targetid"].long()

        n = self.spec_tokens.shape[0]
        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=generator)
        n_val = max(1, int(round(n * val_fraction))) if n > 1 else 0

        if split == "train":
            self.indices = perm[n_val:]
        elif split in {"val", "valid", "validation"}:
            self.indices = perm[:n_val]
        elif split == "all":
            self.indices = torch.arange(n)
        else:
            raise ValueError("split must be 'train', 'val', or 'all'")

        if len(self.indices) == 0:
            raise ValueError(f"Split {split!r} is empty for cache with {n} rows")

    def __len__(self) -> int:
        return int(self.indices.numel())

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        i = int(self.indices[index])
        return {
            SPEC_KEY: self.spec_tokens[i],
            Z_KEY: self.z_tokens[i],
            "z": self.z[i],
            "targetid": self.targetid[i],
        }


def batch_to_input_dict(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        SPEC_KEY: batch[SPEC_KEY].to(device=device, dtype=torch.long),
        Z_KEY: batch[Z_KEY].to(device=device, dtype=torch.long).view(-1, 1),
    }


def make_always_mask_z(
    tokens: dict[str, torch.Tensor],
    spectrum_mask_prob: float = 0.15,
) -> dict[str, torch.Tensor]:
    spec = tokens[SPEC_KEY]
    z = tokens[Z_KEY]
    spec_mask = torch.rand(spec.shape, device=spec.device) < spectrum_mask_prob

    # Guarantee a reconstruction target for every sample during training.
    empty = ~spec_mask.any(dim=1)
    if spectrum_mask_prob > 0 and empty.any():
        cols = torch.randint(0, spec.shape[1], (int(empty.sum()),), device=spec.device)
        spec_mask[empty, cols] = True

    return {
        SPEC_KEY: spec_mask,
        Z_KEY: torch.ones(z.shape, dtype=torch.bool, device=z.device),
    }


def posttrain_loss(
    logits: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    input_mask: dict[str, torch.Tensor],
    lambda_z: float = 5.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    spec_logits = logits[SPEC_KEY]
    z_logits = logits[Z_KEY]
    spec_targets = targets[SPEC_KEY]
    z_targets = targets[Z_KEY].view(-1)
    spec_mask = input_mask[SPEC_KEY]

    spec_loss = F.cross_entropy(spec_logits[spec_mask], spec_targets[spec_mask])
    z_loss = F.cross_entropy(z_logits.view(z_logits.shape[0], -1), z_targets)
    loss = spec_loss + lambda_z * z_loss

    with torch.no_grad():
        z_pred = z_logits.argmax(dim=-1).view(-1)
        z_acc = (z_pred == z_targets).float().mean()

    return loss, {
        "loss": float(loss.detach().cpu()),
        "spec_loss": float(spec_loss.detach().cpu()),
        "z_loss": float(z_loss.detach().cpu()),
        "z_token_acc": float(z_acc.detach().cpu()),
    }


@lru_cache(maxsize=1)
def _get_z_buckets() -> torch.Tensor:
    """Load AION's actual redshift bucket table from the pretrained Z codec."""
    from aion.codecs import CodecManager
    from aion.modalities import Z as ZModality

    codec_manager = CodecManager(device="cpu")
    codec = codec_manager._load_codec(ZModality)
    return codec.quantizer.buckets.detach().cpu().float()


def z_token_to_value(token: torch.Tensor) -> torch.Tensor:
    """Decode AION z-token indices to redshift values using codec buckets."""
    buckets = _get_z_buckets()
    idx = token.long().cpu().clamp(0, len(buckets) - 1)
    return buckets[idx]


@torch.no_grad()
def redshift_metrics(logits: dict[str, torch.Tensor], true_z: torch.Tensor) -> dict[str, float]:
    pred_token = logits[Z_KEY].argmax(dim=-1).view(-1).cpu()
    z_pred = z_token_to_value(pred_token)
    z_true = true_z.float().cpu().view(-1)
    dz = z_pred - z_true

    buckets = _get_z_buckets()
    expected_token = torch.bucketize(z_true, buckets).clamp(0, len(buckets) - 1)
    return {
        "mae": float(dz.abs().mean()),
        "rmse": float(torch.sqrt((dz**2).mean())),
        "median_abs": float(dz.abs().median()),
        "token_acc": float((pred_token == expected_token).float().mean()),
    }


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
