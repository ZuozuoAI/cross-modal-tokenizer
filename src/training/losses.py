import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class MultiModalLoss(nn.Module):
    """
    Combined loss for cross-modal tokenizer training.

    Components:
      - reconstruction loss (L1/L2) per modality
      - RVQ commitment loss
      - cross-modal contrastive loss (InfoNCE)
      - optional STFT spectral loss for audio
    """

    def __init__(
        self,
        commit_weight: float = 0.25,
        contrastive_weight: float = 0.1,
        spectral_weight: float = 0.5,
        temperature: float = 0.07,
        recon_loss: str = "l1",  # "l1" | "l2"
    ):
        super().__init__()
        self.commit_weight = commit_weight
        self.contrastive_weight = contrastive_weight
        self.spectral_weight = spectral_weight
        self.temperature = temperature
        self.recon_fn = F.l1_loss if recon_loss == "l1" else F.mse_loss

    def spectral_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Multi-scale STFT magnitude loss for audio reconstruction."""
        total = 0.0
        for n_fft in [512, 1024, 2048]:
            window = torch.hann_window(n_fft, device=pred.device)
            kw = dict(n_fft=n_fft, hop_length=n_fft // 4, win_length=n_fft, window=window, return_complex=True)
            pred_mag = torch.stft(pred.squeeze(1), **kw).abs()
            tgt_mag = torch.stft(target.squeeze(1), **kw).abs()
            total = total + self.recon_fn(pred_mag, tgt_mag)
        return total / 3

    def contrastive_loss(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """InfoNCE loss between two sets of embeddings (B, D)."""
        a = F.normalize(a, dim=-1)
        b = F.normalize(b, dim=-1)
        logits = a @ b.t() / self.temperature
        labels = torch.arange(len(a), device=a.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2

    def forward(
        self,
        # audio
        audio_pred: Optional[torch.Tensor] = None,
        audio_target: Optional[torch.Tensor] = None,
        # image
        image_pred: Optional[torch.Tensor] = None,
        image_target: Optional[torch.Tensor] = None,
        # text
        text_pred: Optional[torch.Tensor] = None,
        text_target: Optional[torch.Tensor] = None,
        # shared
        commit_loss: float = 0.0,
        audio_embed: Optional[torch.Tensor] = None,
        image_embed: Optional[torch.Tensor] = None,
        text_embed: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        losses = {}
        total = 0.0

        if audio_pred is not None and audio_target is not None:
            recon = self.recon_fn(audio_pred, audio_target)
            spec = self.spectral_loss(audio_pred, audio_target)
            losses["audio_recon"] = recon
            losses["audio_spectral"] = spec
            total = total + recon + self.spectral_weight * spec

        if image_pred is not None and image_target is not None:
            recon = self.recon_fn(image_pred, image_target)
            losses["image_recon"] = recon
            total = total + recon

        if text_pred is not None and text_target is not None:
            recon = self.recon_fn(text_pred, text_target)
            losses["text_recon"] = recon
            total = total + recon

        losses["commitment"] = torch.tensor(commit_loss)
        total = total + self.commit_weight * commit_loss

        # Cross-modal contrastive pairs
        if audio_embed is not None and image_embed is not None:
            c = self.contrastive_loss(audio_embed, image_embed)
            losses["contrastive_av"] = c
            total = total + self.contrastive_weight * c

        if audio_embed is not None and text_embed is not None:
            c = self.contrastive_loss(audio_embed, text_embed)
            losses["contrastive_at"] = c
            total = total + self.contrastive_weight * c

        losses["total"] = total
        return losses
