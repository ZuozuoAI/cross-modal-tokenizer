#!/usr/bin/env python3
"""
Encode audio/image/text into discrete tokens using a trained checkpoint.

Usage:
    python scripts/encode.py --audio path/to/audio.wav --checkpoint checkpoints/best.ckpt
    python scripts/encode.py --image path/to/image.jpg --checkpoint checkpoints/best.ckpt
"""
import sys
import argparse
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from models.audio_encoder import AudioEncoder
from models.joint_rvq import CrossModalProjector
from utils.audio_utils import load_audio


def load_model(checkpoint_path: str, device: str = "cpu"):
    state = torch.load(checkpoint_path, map_location=device)
    # TODO: load model config from checkpoint
    raise NotImplementedError("Full inference pipeline coming soon — need to bundle config with checkpoint")


def encode_audio(audio_path: str, model, projector, device: str = "cpu", n_stages: int = 8):
    wav, _ = load_audio(audio_path)
    wav = wav.unsqueeze(0).to(device)
    with torch.no_grad():
        z = model(wav)
        _, indices, _ = projector.encode(z, "audio", n_active=n_stages)
    return indices  # list of (1, T) tensors per stage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--n_stages", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model, projector = load_model(args.checkpoint, args.device)

    if args.audio:
        tokens = encode_audio(args.audio, model, projector, args.device, args.n_stages)
        for i, t in enumerate(tokens):
            print(f"Stage {i}: {t.tolist()}")


if __name__ == "__main__":
    main()
