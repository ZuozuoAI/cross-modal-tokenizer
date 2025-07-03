"""
Full forward pass pipeline that ties encoders + projector + decoders together.
Used by the trainer's _forward_step to compute losses.
"""
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn

from models.audio_encoder import AudioEncoder
from models.image_encoder import ImageEncoder
from models.text_encoder import TextEncoder
from models.joint_rvq import CrossModalProjector
from models.decoder import AudioDecoder, ImageDecoder


class CrossModalTokenizerPipeline(nn.Module):
    def __init__(
        self,
        audio_encoder: AudioEncoder,
        image_encoder: ImageEncoder,
        text_encoder: TextEncoder,
        projector: CrossModalProjector,
        audio_decoder: AudioDecoder,
        image_decoder: ImageDecoder,
    ):
        super().__init__()
        self.audio_enc = audio_encoder
        self.image_enc = image_encoder
        self.text_enc = text_encoder
        self.projector = projector
        self.audio_dec = audio_decoder
        self.image_dec = image_decoder

    def forward(self, batch: Dict) -> Dict:
        out = {}

        if "audio" in batch:
            z_a = self.audio_enc(batch["audio"])
            z_q_a, idxs_a, commit_a = self.projector.encode(z_a, "audio")
            recon_a = self.audio_dec(z_q_a)
            out.update({"audio_pred": recon_a, "audio_z": z_q_a.mean(-1), "commit_a": commit_a})

        if "image" in batch:
            z_i = self.image_enc(batch["image"])
            z_q_i, idxs_i, commit_i = self.projector.encode(z_i, "image")
            recon_i = self.image_dec(z_q_i)
            out.update({"image_pred": recon_i, "image_z": z_q_i[:, 0, :], "commit_i": commit_i})

        if "input_ids" in batch:
            z_t = self.text_enc(batch["input_ids"], batch.get("attention_mask"))
            z_q_t, _, commit_t = self.projector.encode(z_t.unsqueeze(1), "text")
            out.update({"text_z": z_q_t.squeeze(1), "commit_t": commit_t})

        total_commit = sum(out.get(k, 0) for k in ["commit_a", "commit_i", "commit_t"])
        out["total_commit"] = total_commit

        return out
