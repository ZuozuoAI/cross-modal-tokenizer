import torch
import torch.nn as nn
from typing import Optional


class TextEncoder(nn.Module):
    """
    Lightweight transformer text encoder.

    For most experiments we'll load a pretrained BERT/RoBERTa and fine-tune
    the projection head only. The scratch variant is here for ablations.
    """

    def __init__(
        self,
        vocab_size: int = 30522,
        max_len: int = 512,
        d_model: int = 768,
        nhead: int = 8,
        num_layers: int = 6,
        embed_dim: int = 512,
        pretrained_name: Optional[str] = None,
        pool: str = "cls",  # "cls" | "mean"
    ):
        super().__init__()
        self.pool = pool
        self.embed_dim = embed_dim

        if pretrained_name is not None:
            try:
                from transformers import AutoModel
                self.backbone = AutoModel.from_pretrained(pretrained_name)
                backbone_dim = self.backbone.config.hidden_size
                self._pretrained = True
            except Exception:
                pretrained_name = None

        if pretrained_name is None:
            self._pretrained = False
            self.token_embed = nn.Embedding(vocab_size, d_model)
            self.pos_embed = nn.Embedding(max_len, d_model)
            layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model * 4, batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
            backbone_dim = d_model

        self.out_proj = nn.Linear(backbone_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (B, L) token ids
            attention_mask: (B, L) 1=real token, 0=pad
        Returns:
            (B, embed_dim) sequence embedding
        """
        if self._pretrained:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            h = out.last_hidden_state
        else:
            B, L = input_ids.shape
            pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
            h = self.token_embed(input_ids) + self.pos_embed(pos)
            if attention_mask is not None:
                key_pad = attention_mask == 0
                h = self.transformer(h, src_key_padding_mask=key_pad)
            else:
                h = self.transformer(h)

        if self.pool == "cls":
            pooled = h[:, 0, :]
        else:
            # mean pooling over non-pad tokens
            mask = attention_mask.unsqueeze(-1).float() if attention_mask is not None else torch.ones_like(h[:, :, :1])
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)

        return self.norm(self.out_proj(pooled))
