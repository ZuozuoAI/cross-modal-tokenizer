"""Unit tests for cross-modal tokenizer components."""

import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.audio_encoder import AudioEncoder
from models.image_encoder import ImageEncoder
from models.joint_rvq import ResidualVQ, CrossModalProjector


@pytest.fixture
def device():
    return torch.device("cpu")


class TestAudioEncoder:
    def test_output_shape(self, device):
        model = AudioEncoder(embed_dim=128).to(device)
        x = torch.randn(2, 1, 16000).to(device)
        out = model(x)
        assert out.dim() == 3
        assert out.shape[1] == 128

    def test_accepts_2d_input(self, device):
        model = AudioEncoder(embed_dim=128).to(device)
        x = torch.randn(2, 16000).to(device)
        out = model(x)
        assert out.shape[0] == 2

    def test_frame_rate(self, device):
        model = AudioEncoder(strides=(2, 4, 5, 8), sample_rate=16000)
        assert model.frame_rate == 16000 // (2 * 4 * 5 * 8)  # 25 Hz


class TestResidualVQ:
    def test_output_shape(self, device):
        rvq = ResidualVQ(embed_dim=64, codebook_size=256, n_stages=4).to(device)
        z = torch.randn(2, 64, 50).to(device)
        z_q, indices, commit = rvq(z)
        assert z_q.shape == z.shape
        assert len(indices) == 4
        assert commit >= 0

    def test_partial_stages(self, device):
        rvq = ResidualVQ(embed_dim=64, codebook_size=256, n_stages=8).to(device)
        z = torch.randn(2, 64, 20).to(device)
        z_q, indices, _ = rvq(z, n_active=4)
        assert len(indices) == 4

    def test_quantization_is_discrete(self, device):
        rvq = ResidualVQ(embed_dim=32, codebook_size=64, n_stages=2).to(device)
        rvq.eval()
        z = torch.randn(1, 32, 10).to(device)
        with torch.no_grad():
            _, idx1, _ = rvq(z)
            _, idx2, _ = rvq(z)
        # same input → same indices in eval mode
        assert torch.equal(idx1[0], idx2[0])


class TestCrossModalProjector:
    def test_encode_decode_audio(self, device):
        proj = CrossModalProjector(
            audio_dim=64, image_dim=128, text_dim=96, shared_dim=32, codebook_size=64, n_rvq_stages=2
        ).to(device)
        z_audio = torch.randn(2, 64, 20).to(device)
        z_q, _, commit = proj.encode(z_audio, "audio")
        assert z_q.shape == (2, 32, 20)
        recon = proj.decode(z_q, "audio")
        assert recon.shape == (2, 64, 20)
