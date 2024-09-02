import torch
import torch.nn as nn
from typing import Optional
try:
    from transformers import ViTModel, ViTConfig
    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False


class PatchEmbedding(nn.Module):
    """Simple patch embedding without pretrained weights."""

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches + 1, embed_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        patches = self.proj(x).flatten(2).transpose(1, 2)  # (B, N, D)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, patches], dim=1) + self.pos_embed
        return x


class ImageEncoder(nn.Module):
    """
    ViT-based image encoder that outputs patch-level or CLS-level embeddings.

    Can operate in two modes:
      - pretrained=True : wraps HuggingFace ViT (requires `transformers`)
      - pretrained=False: lightweight from-scratch ViT for quick experiments
    """

    def __init__(
        self,
        embed_dim: int = 512,
        img_size: int = 224,
        patch_size: int = 16,
        pretrained: bool = False,
        pretrained_model: str = "google/vit-base-patch16-224",
        output_patches: bool = True,
    ):
        super().__init__()
        self.output_patches = output_patches
        self.embed_dim = embed_dim

        if pretrained and _HAS_TRANSFORMERS:
            self.vit = ViTModel.from_pretrained(pretrained_model)
            vit_dim = self.vit.config.hidden_size
        else:
            # lightweight scratch ViT (6 layers, 8 heads)
            self.patch_embed = PatchEmbedding(img_size, patch_size, embed_dim=768)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=768, nhead=8, dim_feedforward=3072, batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)
            self.vit = None
            vit_dim = 768

        self.out_proj = nn.Linear(vit_dim, embed_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: (B, 3, H, W) normalized image tensor
        Returns:
            (B, N+1, embed_dim) if output_patches else (B, embed_dim)
        """
        if self.vit is not None:
            out = self.vit(pixel_values=pixel_values)
            h = out.last_hidden_state  # (B, N+1, vit_dim)
        else:
            h = self.transformer(self.patch_embed(pixel_values))

        projected = self.out_proj(h)
        if self.output_patches:
            return projected          # (B, N+1, embed_dim)
        return projected[:, 0, :]    # CLS token only
