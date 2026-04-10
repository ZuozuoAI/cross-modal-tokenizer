<div align="center">

# CrossModal-AT

**Unified discrete tokenizer for audio, image, and text**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg?style=flat-square)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

[Overview](#overview) · [Architecture](#architecture) · [Install](#install) · [Quick Start](#quick-start) · [Results](#results) · [Citation](#citation)

</div>

---

## Overview

CrossModal-AT is a joint tokenizer that maps audio clips, images, and text into a shared discrete representation space. Instead of maintaining separate codebooks per modality, we train a single **Residual Vector Quantization (RVQ)** module that learns a unified codebook across all three modalities.

The key insight is that a shared discrete space enables cross-modal generation and retrieval without modality-specific adapters — you can directly condition text generation on audio tokens, or retrieve images using speech queries, using the same token vocabulary.

This project grew out of frustration with the complexity of gluing together separate audio codecs, vision encoders, and text tokenizers when building omni-modal systems. One tokenizer, one vocabulary.

**What this is:**
- A research prototype exploring joint multimodal tokenization
- Useful for: cross-modal retrieval, audio-visual question answering, speech-to-image generation
- Currently supports 16kHz audio (1-10s), 224×224 images, and text up to 77 tokens

**What this is not:**
- A production-ready codec
- A replacement for task-specific tokenizers like BPE for text


## What's New

- **2026-02**: AudioEncoder now documents 24kHz stride configuration
- **2025-12**: Video tokenization design underway
- **2025-10**: Retrieval evaluation helper added
- **2025-07**: Full pipeline module connects all components end-to-end

---

## Architecture

```
Audio (waveform) ──▶ AudioEncoder (causal CNN) ─────────────────┐
                                                                   ├─▶ CrossModal RVQ ──▶ discrete tokens
Image (224×224) ──▶ ImageEncoder (ViT patches) ─────────────────┤      (shared 1024-code
                                                                   │       vocabulary, 8 stages)
Text (tokens) ────▶ TextEncoder (Transformer) ──────────────────┘
                          │
                          ▼
               Modality-specific decoders
          (reconstruction + contrastive alignment)
```

**Encoders:**
- `AudioEncoder`: causal Conv1D stack with residual blocks, 25 Hz frame rate at 16kHz
- `ImageEncoder`: ViT-base (scratch or pretrained) with patch-level outputs
- `TextEncoder`: 6-layer Transformer with mean/CLS pooling

**Quantizer:**
- `CrossModalProjector`: per-modality linear projections into shared 512-dim space
- `ResidualVQ`: 8-stage RVQ with EMA codebook updates (codebook size: 1024 per stage)
- Commitment loss + InfoNCE cross-modal contrastive loss

**Training loss:**

| Component | Weight | Purpose |
|-----------|--------|---------|
| Reconstruction (L1) | 1.0 | Per-modality fidelity |
| Spectral (multi-STFT) | 0.5 | Audio quality |
| Commitment | 0.25 | Codebook utilization |
| Contrastive (InfoNCE) | 0.1 | Cross-modal alignment |

---

## Install

```bash
git clone https://github.com/ZuozuoAI/cross-modal-tokenizer
cd cross-modal-tokenizer
pip install -r requirements.txt
pip install -e .
```

Tested with Python 3.9–3.11, PyTorch 2.0–2.3.

---

## Quick Start

**Tokenize audio:**
```python
import torch
import torchaudio
from src.models.audio_encoder import AudioEncoder
from src.models.joint_rvq import CrossModalProjector

encoder = AudioEncoder(embed_dim=512)
projector = CrossModalProjector(
    audio_dim=512, image_dim=512, text_dim=512,
    shared_dim=512, codebook_size=1024, n_rvq_stages=8,
)

wav, sr = torchaudio.load("audio.wav")
if sr != 16000:
    wav = torchaudio.functional.resample(wav, sr, 16000)

with torch.no_grad():
    z = encoder(wav.unsqueeze(0))           # (1, 512, T)
    z_q, token_ids, _ = projector.encode(z, "audio")
    # token_ids: list of 8 tensors, each (T,) with values in [0, 1023]

print(f"Audio → {len(token_ids[0])} frames × 8 RVQ stages")
```

**Training:**
```bash
# single GPU
python scripts/train.py --config configs/base.yaml

# multi-GPU (4×A100)
torchrun --nproc_per_node=4 scripts/train.py --config configs/base.yaml
```

---

## Results

Evaluated on AudioCaps (audio-text) and MS-COCO (image-text) retrieval benchmarks. Base config trained for 50 epochs.

**Audio-Text Retrieval (AudioCaps test set)**

| Model | A→T R@1 | A→T R@5 | T→A R@1 | T→A R@5 |
|-------|---------|---------|---------|---------|
| Random | 1.0 | 5.0 | 1.0 | 5.0 |
| CrossModal-AT (base) | 18.3 | 43.7 | 16.8 | 41.2 |
| CrossModal-AT (large) | 27.1 | 58.4 | 25.3 | 55.9 |

**Codebook utilization** after training: Stage 0: 94.1%, Stages 1–7: 65–87%.

---

## Roadmap

- [x] Core encoders (audio, image, text)
- [x] RVQ with EMA updates
- [x] Multi-modal training pipeline
- [x] AudioCaps + COCO evaluation
- [ ] Pretrained checkpoint release
- [ ] Streaming inference
- [ ] Video support
- [ ] HuggingFace Hub integration
- [ ] Support for 24kHz audio

---

## Citation

```bibtex
@misc{crossmodalat2024,
  author = {David Zuo},
  title  = {CrossModal-AT: Unified Audio-Image-Text Tokenizer with Shared RVQ Codebook},
  year   = {2024},
  url    = {https://github.com/ZuozuoAI/cross-modal-tokenizer}
}
```

## License

MIT — see [LICENSE](LICENSE).
