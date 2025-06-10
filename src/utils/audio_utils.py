import torch
import torchaudio
import numpy as np
from pathlib import Path
from typing import Optional, Tuple


def load_audio(path: str, target_sr: int = 16000, mono: bool = True) -> Tuple[torch.Tensor, int]:
    wav, sr = torchaudio.load(path)
    if mono and wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav, target_sr


def save_audio(path: str, waveform: torch.Tensor, sample_rate: int = 16000):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    torchaudio.save(path, waveform.cpu(), sample_rate)


def chunk_audio(waveform: torch.Tensor, chunk_len: int, overlap: int = 0, pad_last: bool = True) -> torch.Tensor:
    """Split waveform into overlapping chunks. Returns (N_chunks, 1, chunk_len)."""
    step = chunk_len - overlap
    chunks = waveform.unfold(-1, chunk_len, step)
    if waveform.dim() == 2:
        return chunks.permute(1, 0, 2)  # (N, C, L)
    return chunks.unsqueeze(1)


def rms_normalize(waveform: torch.Tensor, target_rms: float = 0.1) -> torch.Tensor:
    rms = waveform.pow(2).mean().sqrt()
    if rms < 1e-8:
        return waveform
    return waveform * (target_rms / rms)
