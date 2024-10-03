import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class UpsampleBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=2 * stride, stride=stride, padding=stride // 2)
        self.res = nn.Sequential(
            nn.ELU(),
            nn.Conv1d(out_ch, out_ch, 3, padding=1),
            nn.ELU(),
            nn.Conv1d(out_ch, out_ch, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.up(x))


class AudioDecoder(nn.Module):
    """Mirrored upsampling decoder for waveform reconstruction from quantized embeddings."""

    def __init__(
        self,
        embed_dim: int = 512,
        base_channels: int = 32,
        channel_mults: Tuple[int, ...] = (16, 8, 4, 2),
        strides: Tuple[int, ...] = (8, 5, 4, 2),
        out_channels: int = 1,
    ):
        super().__init__()
        self.init_conv = nn.Conv1d(embed_dim, base_channels * channel_mults[0], 1)
        blocks, in_ch = [], base_channels * channel_mults[0]
        for mult, s in zip(channel_mults, strides):
            out_ch = base_channels * mult // 2 if mult > 2 else base_channels
            blocks.append(UpsampleBlock(in_ch, out_ch, stride=s))
            in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.out = nn.Sequential(
            nn.ELU(),
            nn.Conv1d(in_ch, out_channels, 7, padding=3),
            nn.Tanh(),
        )

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        h = self.init_conv(z_q)
        for blk in self.blocks:
            h = blk(h)
        return self.out(h)


class ImageDecoder(nn.Module):
    """Lightweight patch-based decoder for image reconstruction."""

    def __init__(self, embed_dim: int = 512, img_size: int = 224, patch_size: int = 16, out_channels: int = 3):
        super().__init__()
        n_patches = (img_size // patch_size) ** 2
        patch_dim = out_channels * patch_size * patch_size
        self.patch_size = patch_size
        self.img_size = img_size
        self.n_patches = n_patches
        self.n_h = img_size // patch_size

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, patch_dim),
        )

    def forward(self, z_q: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_q: (B, N, embed_dim) patch embeddings (drop CLS token if present)
        Returns:
            (B, C, H, W) reconstructed image
        """
        if z_q.shape[1] == self.n_patches + 1:
            z_q = z_q[:, 1:, :]  # drop CLS

        B, N, D = z_q.shape
        patches = self.mlp(z_q)  # (B, N, C*P*P)
        p = self.patch_size
        C = patches.shape[-1] // (p * p)
        patches = patches.reshape(B, self.n_h, self.n_h, C, p, p)
        img = patches.permute(0, 3, 1, 4, 2, 5).reshape(B, C, self.img_size, self.img_size)
        return img
