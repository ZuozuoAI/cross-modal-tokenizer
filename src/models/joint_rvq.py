import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


class VectorQuantizer(nn.Module):
    """
    Single-stage vector quantizer with EMA codebook updates.

    EMA updates are more stable than straight-through gradient for larger
    codebooks. During inference, commitment loss is skipped.
    """

    def __init__(self, codebook_size: int, embed_dim: int, decay: float = 0.99, eps: float = 1e-5):
        super().__init__()
        self.K = codebook_size
        self.D = embed_dim
        self.decay = decay
        self.eps = eps

        embed = torch.randn(codebook_size, embed_dim)
        self.register_buffer("embed", embed)
        self.register_buffer("embed_avg", embed.clone())
        self.register_buffer("cluster_size", torch.ones(codebook_size))

    @torch.no_grad()
    def _ema_update(self, flat_inputs: torch.Tensor, encodings: torch.Tensor):
        """Update codebook via exponential moving average."""
        n = encodings.sum(0)
        self.cluster_size.mul_(self.decay).add_(n, alpha=1 - self.decay)

        embed_sum = encodings.t() @ flat_inputs
        self.embed_avg.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)

        # Laplace smoothing to avoid division by zero for dead codes
        n_smooth = (self.cluster_size + self.eps) / (self.cluster_size.sum() + self.K * self.eps)
        self.embed = self.embed_avg / n_smooth.unsqueeze(1)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z: (B, D, T) or (B, N, D) continuous embeddings
        Returns:
            z_q: quantized embeddings (same shape as z)
            indices: (B*T,) codebook indices
            commitment_loss: scalar
        """
        # Normalize to (N, D) for distance computation
        if z.dim() == 3 and z.shape[1] == self.D:
            # (B, D, T) → (B*T, D)
            B, D, T = z.shape
            z_flat = z.permute(0, 2, 1).reshape(-1, D)
        else:
            z_flat = z.reshape(-1, self.D)

        # L2 distance to codebook
        dist = (
            z_flat.pow(2).sum(1, keepdim=True)
            - 2 * z_flat @ self.embed.t()
            + self.embed.pow(2).sum(1)
        )
        indices = dist.argmin(dim=1)
        encodings = F.one_hot(indices, self.K).float()

        z_q_flat = self.embed[indices]

        if self.training:
            self._ema_update(z_flat, encodings)

        commitment_loss = F.mse_loss(z_flat, z_q_flat.detach())
        # Straight-through estimator
        z_q_flat = z_flat + (z_q_flat - z_flat).detach()

        if z.dim() == 3 and z.shape[1] == self.D:
            z_q = z_q_flat.reshape(B, T, D).permute(0, 2, 1)
        else:
            z_q = z_q_flat.reshape(z.shape)

        return z_q, indices, commitment_loss


class ResidualVQ(nn.Module):
    """
    Residual Vector Quantization (RVQ) with N cascaded quantizers.

    Each stage quantizes the residual of the previous stage.
    The number of active stages can be varied at runtime (e.g., lower
    bitrate = fewer stages).
    """

    def __init__(
        self,
        embed_dim: int = 512,
        codebook_size: int = 1024,
        n_stages: int = 8,
        decay: float = 0.99,
    ):
        super().__init__()
        self.n_stages = n_stages
        self.quantizers = nn.ModuleList(
            [VectorQuantizer(codebook_size, embed_dim, decay) for _ in range(n_stages)]
        )

    def forward(
        self,
        z: torch.Tensor,
        n_active: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """
        Args:
            z: input embeddings (B, D, T)
            n_active: number of quantizer stages to use (defaults to self.n_stages)
        Returns:
            z_q: quantized output (same shape as z)
            all_indices: list of index tensors per stage
            total_commit_loss: sum of commitment losses
        """
        n_active = n_active or self.n_stages
        residual = z
        z_q = torch.zeros_like(z)
        all_indices, total_commit = [], 0.0

        for i in range(n_active):
            q_out, idx, commit = self.quantizers[i](residual)
            residual = residual - q_out.detach()
            z_q = z_q + q_out
            all_indices.append(idx)
            total_commit = total_commit + commit

        return z_q, all_indices, total_commit


class CrossModalProjector(nn.Module):
    """
    Per-modality linear projections → shared RVQ codebook space.

    Each modality gets its own in-projection; after quantization a shared
    out-projection maps back to modality-specific spaces for reconstruction.
    """

    def __init__(
        self,
        audio_dim: int,
        image_dim: int,
        text_dim: int,
        shared_dim: int = 512,
        codebook_size: int = 1024,
        n_rvq_stages: int = 8,
    ):
        super().__init__()
        self.audio_in = nn.Linear(audio_dim, shared_dim)
        self.image_in = nn.Linear(image_dim, shared_dim)
        self.text_in = nn.Linear(text_dim, shared_dim)

        self.rvq = ResidualVQ(shared_dim, codebook_size, n_rvq_stages)

        self.audio_out = nn.Linear(shared_dim, audio_dim)
        self.image_out = nn.Linear(shared_dim, image_dim)
        self.text_out = nn.Linear(shared_dim, text_dim)

        self._modality_projs = {
            "audio": (self.audio_in, self.audio_out),
            "image": (self.image_in, self.image_out),
            "text": (self.text_in, self.text_out),
        }

    def encode(self, z: torch.Tensor, modality: str, n_active: Optional[int] = None):
        proj_in, _ = self._modality_projs[modality]
        # z may be (B, D, T) for audio or (B, N, D) for image/text
        if z.dim() == 3 and z.shape[-1] != proj_in.in_features:
            z_proj = proj_in(z.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            z_proj = proj_in(z)
        return self.rvq(z_proj, n_active=n_active)

    def decode(self, z_q: torch.Tensor, modality: str) -> torch.Tensor:
        _, proj_out = self._modality_projs[modality]
        if z_q.dim() == 3 and z_q.shape[1] != proj_out.in_features:
            return proj_out(z_q.permute(0, 2, 1)).permute(0, 2, 1)
        return proj_out(z_q)
