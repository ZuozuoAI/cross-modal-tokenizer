"""Evaluation metrics for cross-modal tokenizer."""

import torch
import numpy as np
from typing import Dict, List, Optional


def cosine_similarity_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute pairwise cosine similarity between two embedding matrices."""
    a = torch.nn.functional.normalize(a, dim=-1)
    b = torch.nn.functional.normalize(b, dim=-1)
    return a @ b.t()


def recall_at_k(sim_matrix: torch.Tensor, k: int = 1) -> float:
    """
    Compute recall@k for retrieval (assuming diagonal is ground truth).

    Args:
        sim_matrix: (N, N) similarity matrix
        k: top-k threshold
    Returns:
        recall@k as a float in [0, 1]
    """
    N = sim_matrix.shape[0]
    ranks = (sim_matrix.argsort(dim=1, descending=True) == torch.arange(N, device=sim_matrix.device).unsqueeze(1)).nonzero()[:, 1]
    return (ranks < k).float().mean().item()


def cross_modal_retrieval(
    audio_embeds: torch.Tensor,
    image_embeds: torch.Tensor,
    text_embeds: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    Compute audio→image and audio→text retrieval metrics (R@1, R@5, R@10).
    """
    results = {}
    sim_ai = cosine_similarity_matrix(audio_embeds, image_embeds)
    for k in [1, 5, 10]:
        results[f"audio_image_R@{k}"] = recall_at_k(sim_ai, k)
        results[f"image_audio_R@{k}"] = recall_at_k(sim_ai.t(), k)

    if text_embeds is not None:
        sim_at = cosine_similarity_matrix(audio_embeds, text_embeds)
        for k in [1, 5, 10]:
            results[f"audio_text_R@{k}"] = recall_at_k(sim_at, k)
            results[f"text_audio_R@{k}"] = recall_at_k(sim_at.t(), k)

    return results


def codebook_utilization(indices: List[torch.Tensor], codebook_size: int) -> Dict[str, float]:
    """
    Analyze codebook usage: active codes, entropy, perplexity.

    Args:
        indices: list of index tensors (one per RVQ stage)
    Returns:
        dict with utilization stats per stage
    """
    results = {}
    for i, idx in enumerate(indices):
        flat = idx.flatten().cpu().numpy()
        unique, counts = np.unique(flat, return_counts=True)
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        perplexity = 2 ** entropy
        utilization = len(unique) / codebook_size
        results[f"stage_{i}_utilization"] = utilization
        results[f"stage_{i}_perplexity"] = float(perplexity)
        results[f"stage_{i}_active_codes"] = len(unique)
    return results


def snr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Signal-to-noise ratio for audio reconstruction."""
    noise = pred - target
    signal_power = target.pow(2).mean()
    noise_power = noise.pow(2).mean()
    return 10 * torch.log10(signal_power / (noise_power + 1e-10)).item()
