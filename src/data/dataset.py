import os
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torchaudio
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class AudioCapsDataset(Dataset):
    """
    AudioCaps dataset loader: audio clips paired with text captions.

    Expects the following directory layout:
        root/
          audiocaps_train.json   (list of {youtube_id, caption, start_time})
          audio/
            {youtube_id}_{start_time}.wav
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        sample_rate: int = 16000,
        max_audio_len: float = 10.0,
        max_text_len: int = 64,
        tokenizer=None,
        audio_transforms=None,
    ):
        self.root = Path(root)
        self.sample_rate = sample_rate
        self.max_samples = int(max_audio_len * sample_rate)
        self.max_text_len = max_text_len
        self.tokenizer = tokenizer
        self.audio_transforms = audio_transforms

        meta_path = self.root / f"audiocaps_{split}.json"
        if meta_path.exists():
            with open(meta_path) as f:
                self.items = json.load(f)
        else:
            # fallback: scan audio dir and use filenames as dummy captions
            audio_dir = self.root / "audio"
            self.items = [
                {"audio_path": str(p), "caption": p.stem.replace("_", " ")}
                for p in sorted(audio_dir.glob("*.wav"))
            ]

    def __len__(self) -> int:
        return len(self.items)

    def _load_audio(self, path: str) -> torch.Tensor:
        wav, sr = torchaudio.load(path)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        # Trim or pad to fixed length
        if wav.shape[1] > self.max_samples:
            start = random.randint(0, wav.shape[1] - self.max_samples)
            wav = wav[:, start : start + self.max_samples]
        else:
            wav = torch.nn.functional.pad(wav, (0, self.max_samples - wav.shape[1]))
        return wav

    def __getitem__(self, idx: int) -> Dict:
        item = self.items[idx]
        audio_path = item.get("audio_path") or str(
            self.root / "audio" / f"{item['youtube_id']}_{item['start_time']}.wav"
        )
        waveform = self._load_audio(audio_path)

        if self.audio_transforms is not None:
            waveform = self.audio_transforms(waveform)

        caption = item["caption"]
        out = {"audio": waveform, "caption": caption}

        if self.tokenizer is not None:
            enc = self.tokenizer(
                caption,
                max_length=self.max_text_len,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            out["input_ids"] = enc["input_ids"].squeeze(0)
            out["attention_mask"] = enc["attention_mask"].squeeze(0)

        return out


class MultiModalPairDataset(Dataset):
    """
    Dataset for aligned (audio, image, text) triples.

    Expects a JSONL file where each line has:
        {"audio": "path/to/audio.wav", "image": "path/to/img.jpg", "caption": "..."}

    Image and audio are optional (some items may only have 2 modalities).
    """

    def __init__(
        self,
        jsonl_path: str,
        audio_processor=None,
        image_processor=None,
        text_tokenizer=None,
        audio_max_len: int = 160000,
        text_max_len: int = 77,
    ):
        self.items = []
        with open(jsonl_path) as f:
            for line in f:
                self.items.append(json.loads(line.strip()))

        self.audio_proc = audio_processor
        self.image_proc = image_processor
        self.text_tok = text_tokenizer
        self.audio_max_len = audio_max_len
        self.text_max_len = text_max_len

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict:
        item = self.items[idx]
        out = {}

        if "audio" in item and os.path.exists(item["audio"]):
            wav, sr = torchaudio.load(item["audio"])
            if wav.shape[0] > 1:
                wav = wav.mean(0, keepdim=True)
            wav = wav[:, : self.audio_max_len]
            if self.audio_proc is not None:
                wav = self.audio_proc(wav)
            out["audio"] = wav

        if "image" in item and os.path.exists(item["image"]):
            img = Image.open(item["image"]).convert("RGB")
            if self.image_proc is not None:
                img = self.image_proc(img)
            out["image"] = img

        if "caption" in item:
            if self.text_tok is not None:
                enc = self.text_tok(
                    item["caption"],
                    max_length=self.text_max_len,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )
                out["input_ids"] = enc["input_ids"].squeeze(0)
                out["attention_mask"] = enc["attention_mask"].squeeze(0)
            else:
                out["caption"] = item["caption"]

        return out
