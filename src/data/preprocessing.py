import torch
import torchaudio
import torchaudio.transforms as T
import numpy as np
from typing import Optional


class AudioPreprocessor:
    """Standard audio preprocessing pipeline for tokenizer training."""

    def __init__(
        self,
        target_sr: int = 16000,
        normalize: bool = True,
        augment: bool = False,
    ):
        self.target_sr = target_sr
        self.normalize = normalize
        self.augment = augment

        if augment:
            self.time_mask = T.TimeMasking(time_mask_param=40)
            self.freq_mask = T.FrequencyMasking(freq_mask_param=10)

    def __call__(self, waveform: torch.Tensor, sr: Optional[int] = None) -> torch.Tensor:
        if sr is not None and sr != self.target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, self.target_sr)

        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)

        # Peak normalize
        if self.normalize:
            peak = waveform.abs().max()
            if peak > 1e-6:
                waveform = waveform / peak

        return waveform


def extract_mel_spectrogram(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    n_mels: int = 80,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
) -> torch.Tensor:
    """Helper: waveform → log-mel spectrogram."""
    transform = T.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
    )
    mel = transform(waveform)
    return torch.log(mel.clamp(min=1e-5))
