"""Cross-modal retrieval evaluation script."""
import torch
from typing import Dict
from .metrics import cross_modal_retrieval, cosine_similarity_matrix


def evaluate_retrieval(model_pipeline, dataloader, device: str = "cpu") -> Dict[str, float]:
    """Run full retrieval evaluation over a dataloader."""
    model_pipeline.eval()
    audio_embeds, image_embeds, text_embeds = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            out = model_pipeline(batch)
            if "audio_z" in out:
                audio_embeds.append(out["audio_z"].cpu())
            if "image_z" in out:
                image_embeds.append(out["image_z"].cpu())
            if "text_z" in out:
                text_embeds.append(out["text_z"].cpu())

    results = {}
    if audio_embeds and image_embeds:
        a = torch.cat(audio_embeds, 0)
        i = torch.cat(image_embeds, 0)
        results.update(cross_modal_retrieval(a, i))
    if audio_embeds and text_embeds:
        a = torch.cat(audio_embeds, 0)
        t = torch.cat(text_embeds, 0)
        results.update(cross_modal_retrieval(a, None, t))
    return results
