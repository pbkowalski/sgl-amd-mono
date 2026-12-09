import pytest

from sgl_amd_mono.ergo.gfx950.global_segment import _configured_asplits


def test_global_splits_default(monkeypatch):
    monkeypatch.delenv("SGLANG_ERGO_GLOBAL_ATTN_SPLITS", raising=False)
    assert _configured_asplits() == 128


@pytest.mark.parametrize("value", ["32", "64", "128"])
def test_global_splits_override(monkeypatch, value):
    monkeypatch.setenv("SGLANG_ERGO_GLOBAL_ATTN_SPLITS", value)
    assert _configured_asplits() == int(value)


@pytest.mark.parametrize("value", ["0", "16", "256", "bad"])
def test_global_splits_reject_invalid_values(monkeypatch, value):
    monkeypatch.setenv("SGLANG_ERGO_GLOBAL_ATTN_SPLITS", value)
    with pytest.raises(ValueError, match="must be 32, 64, or 128"):
        _configured_asplits()
