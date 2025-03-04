"""Visualization helpers for debugging tokenizer outputs."""

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import List, Optional


def plot_codebook_usage(usage_counts: torch.Tensor, stage: int = 0, save_path: Optional[str] = None):
    """Bar chart of codebook entry usage frequency."""
    fig, ax = plt.subplots(figsize=(12, 4))
    counts = usage_counts.cpu().numpy()
    ax.bar(range(len(counts)), counts, width=1.0, color="steelblue", alpha=0.8)
    ax.set_xlabel("Codebook index")
    ax.set_ylabel("Usage count")
    ax.set_title(f"RVQ Stage {stage} — codebook utilization ({(counts > 0).mean()*100:.1f}% active)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()
    return fig


def plot_reconstruction(original: torch.Tensor, reconstructed: torch.Tensor, sample_rate: int = 16000,
                        save_path: Optional[str] = None):
    """Side-by-side waveform comparison."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 5))
    for ax, wav, title in zip(axes, [original, reconstructed], ["Original", "Reconstructed"]):
        t = np.arange(wav.shape[-1]) / sample_rate
        ax.plot(t, wav.squeeze().cpu().numpy(), linewidth=0.5, color="navy")
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylim(-1.1, 1.1)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()
    return fig


def plot_embedding_tsne(embeddings: torch.Tensor, labels: Optional[List[str]] = None,
                         save_path: Optional[str] = None):
    """t-SNE visualization of cross-modal embeddings."""
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("sklearn required for t-SNE: pip install scikit-learn")
        return None

    embs = embeddings.cpu().numpy()
    tsne = TSNE(n_components=2, perplexity=min(30, len(embs) - 1), random_state=42)
    coords = tsne.fit_transform(embs)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(coords[:, 0], coords[:, 1], c=range(len(coords)), cmap="tab10", s=10, alpha=0.7)
    if labels:
        for i, label in enumerate(labels[:50]):
            ax.annotate(label[:20], coords[i], fontsize=6, alpha=0.6)
    ax.set_title("Cross-modal embedding t-SNE")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close()
    return fig
