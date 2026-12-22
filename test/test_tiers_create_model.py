"""Every hardware tier must build through ``create_model`` (no weights downloaded)."""
import pytest
import torch

from ww_trainer import factory
from ww_trainer.tiers import HARDWARE_TIERS


class _StubExtractor(torch.nn.Module):
    feature_dim = 64

    def forward(self, x):
        return x


@pytest.fixture
def stub_featurizers(monkeypatch):
    monkeypatch.setattr(factory, "load_pretrained_featurizer", lambda *a, **k: _StubExtractor())
    monkeypatch.setattr(factory, "OnnxFeatureExtractor", lambda *a, **k: _StubExtractor())


@pytest.mark.parametrize("name", sorted(HARDWARE_TIERS))
def test_tier_builds(name, stub_featurizers):
    tc = HARDWARE_TIERS[name]
    model = factory.create_model(
        tc.head_arch, "wakehubert", featurizer_type=tc.extractor_type,
        hidden_dim=tc.hidden_dim, bidirectional=tc.bidirectional,
        gru_n_layers=tc.gru_n_layers, n_mfcc=tc.n_mfcc, device="cpu")
    assert model is not None


def test_large_tier_featurizer_is_wakehubert():
    assert HARDWARE_TIERS["large"].extractor_type == "wakehubert"
