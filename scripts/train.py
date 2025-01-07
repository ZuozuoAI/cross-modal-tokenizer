#!/usr/bin/env python3
"""
Training entry point for CrossModal-AT.

Usage:
    # single GPU
    python scripts/train.py --config configs/base.yaml

    # multi-GPU (DDP)
    torchrun --nproc_per_node=4 scripts/train.py --config configs/base.yaml
"""

import sys
import os
import logging
import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.audio_encoder import AudioEncoder
from models.image_encoder import ImageEncoder
from models.text_encoder import TextEncoder
from models.joint_rvq import CrossModalProjector
from models.decoder import AudioDecoder, ImageDecoder
from training.losses import MultiModalLoss
from data.dataset import MultiModalPairDataset
from data.preprocessing import AudioPreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_model(cfg):
    audio_enc = AudioEncoder(**cfg.model.audio_encoder)
    image_enc = ImageEncoder(**cfg.model.image_encoder)
    text_enc = TextEncoder(**cfg.model.text_encoder)
    projector = CrossModalProjector(
        audio_dim=cfg.model.audio_encoder.embed_dim,
        image_dim=cfg.model.image_encoder.embed_dim,
        text_dim=cfg.model.text_encoder.embed_dim,
        **cfg.model.joint_rvq,
    )
    audio_dec = AudioDecoder(embed_dim=cfg.model.joint_rvq.shared_dim)
    image_dec = ImageDecoder(embed_dim=cfg.model.joint_rvq.shared_dim)
    return audio_enc, image_enc, text_enc, projector, audio_dec, image_dec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    # Build model components
    components = build_model(cfg)
    logger.info("Model built successfully")

    # TODO: wire up full trainer + dataset here
    # For now just validate forward pass
    audio_enc, image_enc, text_enc, projector, audio_dec, image_dec = components
    total_params = sum(p.numel() for c in components for p in c.parameters())
    logger.info(f"Total parameters: {total_params:,}")


if __name__ == "__main__":
    main()
