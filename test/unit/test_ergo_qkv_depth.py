import pytest

from sgl_amd_mono.ergo.gfx950.swa_segment import (
    DEPTH,
    _resolved_qkv_at,
    _resolved_qkv_depth,
)


def test_qkv_at_default_and_override(monkeypatch):
    monkeypatch.delenv("SGLANG_ERGO_VERIFY_QKV_AT", raising=False)
    assert _resolved_qkv_at(None) == "route_sum"
    monkeypatch.setenv("SGLANG_ERGO_VERIFY_QKV_AT", "wait")
    assert _resolved_qkv_at(None) == "wait"
    assert _resolved_qkv_at("route_sum") == "route_sum"


def test_qkv_at_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("SGLANG_ERGO_VERIFY_QKV_AT", "bad")
    with pytest.raises(ValueError, match="must be route_sum or wait"):
        _resolved_qkv_at(None)


def test_qkv_depth_default(monkeypatch):
    monkeypatch.delenv("SGLANG_ERGO_VERIFY_QKV_DEPTH", raising=False)
    assert _resolved_qkv_depth(None) == DEPTH


def test_qkv_depth_override(monkeypatch):
    monkeypatch.setenv("SGLANG_ERGO_VERIFY_QKV_DEPTH", "24")
    assert _resolved_qkv_depth(None) == 24
    assert _resolved_qkv_depth(8) == 8


@pytest.mark.parametrize("value", ["0", "33", "bad"])
def test_qkv_depth_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("SGLANG_ERGO_VERIFY_QKV_DEPTH", value)
    with pytest.raises(ValueError, match="must be an integer from 1 to 32"):
        _resolved_qkv_depth(None)
