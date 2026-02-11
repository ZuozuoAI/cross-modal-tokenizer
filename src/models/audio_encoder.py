import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class CausalConv1d(nn.Module):
    """1D convolution with causal padding (no future context leakage)."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        self._pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, stride=stride, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self._pad, 0)))


class ResBlock(nn.Module):
    def __init__(self, ch: int, kernel: int = 3, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.ELU(),
            CausalConv1d(ch, ch, kernel, dilation=dilation),
            nn.ELU(),
            nn.Conv1d(ch, ch, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DownsampleBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        self.down = CausalConv1d(in_ch, out_ch, kernel=2 * stride, stride=stride)
        self.res = nn.Sequential(
            ResBlock(out_ch, dilation=1),
            ResBlock(out_ch, dilation=3),
            ResBlock(out_ch, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.down(x))


class AudioEncoder(nn.Module):
    """
    Causal convolutional encoder: waveform → frame-level continuous embeddings.

    Downsampling strides control the output frame rate:
      frame_rate = sample_rate / prod(strides)

    Default config gives 25 Hz frame rate at 16 kHz (stride product = 640).
    For 24 kHz, increase strides to keep frame rate ~25 Hz: strides=(2, 4, 5, 12).
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        channel_mults: Tuple[int, ...] = (2, 4, 8, 16),
        strides: Tuple[int, ...] = (2, 4, 5, 8),
        embed_dim: int = 512,
        sample_rate: int = 16000,
    ):
        super().__init__()
        assert len(channel_mults) == len(strides)

        self.embed_dim = embed_dim
        self.sample_rate = sample_rate
        self.frame_rate = sample_rate // (strides[0] * strides[1] * strides[2] * strides[3])

        self.init_conv = CausalConv1d(in_channels, base_channels, kernel=7)

        blocks, in_ch = [], base_channels
        for mult, s in zip(channel_mults, strides):
            out_ch = base_channels * mult
            blocks.append(DownsampleBlock(in_ch, out_ch, stride=s))
            in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)

        self.out_proj = nn.Sequential(
            nn.ELU(),
            nn.Conv1d(in_ch, embed_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T) or (B, 1, T) waveform
        Returns:
            (B, embed_dim, T') frame embeddings
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.init_conv(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(h)
