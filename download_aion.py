#!/usr/bin/env python3
"""Download and verify the AION-base checkpoint and tokenizer codecs."""

from __future__ import annotations

import argparse

import torch

from aion_posttrain_utils import MODEL_NAME, count_parameters, load_aion_base, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AION-base into the HF cache")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu")
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"device: {device}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda device: {torch.cuda.get_device_name(0)}")

    print(f"loading {MODEL_NAME} ...")
    model = load_aion_base(device=device, train=False)
    total, trainable = count_parameters(model)
    print(f"params: {total / 1e6:.1f}M total, {trainable / 1e6:.1f}M trainable")

    print("loading CodecManager codecs for DESISpectrum and Z ...")
    from aion.codecs import CodecManager
    from aion.modalities import DESISpectrum, Z

    codec_manager = CodecManager(device=device)
    codec_manager._load_codec(DESISpectrum).to(device)
    codec_manager._load_codec(Z).to(device)
    print("done")


if __name__ == "__main__":
    main()
