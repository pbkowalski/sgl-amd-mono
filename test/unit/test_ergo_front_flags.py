import pytest

from sgl_amd_mono.ergo.gfx950.swa_segment import _bool_env


def test_front_flag_default(monkeypatch):
    monkeypatch.delenv("SGLANG_ERGO_TEST_FLAG", raising=False)
    assert _bool_env("SGLANG_ERGO_TEST_FLAG") is False


@pytest.mark.parametrize(("value", "expected"), [("0", False), ("1", True)])
def test_front_flag_override(monkeypatch, value, expected):
    monkeypatch.setenv("SGLANG_ERGO_TEST_FLAG", value)
    assert _bool_env("SGLANG_ERGO_TEST_FLAG") is expected


def test_front_flag_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("SGLANG_ERGO_TEST_FLAG", "true")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        _bool_env("SGLANG_ERGO_TEST_FLAG")
