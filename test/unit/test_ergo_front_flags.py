import pytest

from sgl_amd_mono.ergo.gfx950.swa_segment import _bool_env, _front_pre, _x_copies


@pytest.mark.parametrize(
    ("value", "expected"), [(None, 1), ("1", 1), ("2", 2), ("4", 4), ("8", 8)]
)
def test_x_copies(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("SGLANG_ERGO_X_COPIES", raising=False)
    else:
        monkeypatch.setenv("SGLANG_ERGO_X_COPIES", value)
    assert _x_copies() == expected


@pytest.mark.parametrize("value", ["x", "0", "3", "16"])
def test_x_copies_rejects_invalid_value(monkeypatch, value):
    monkeypatch.setenv("SGLANG_ERGO_X_COPIES", value)
    with pytest.raises(ValueError, match="must be one of 1, 2, 4, or 8"):
        _x_copies()


@pytest.mark.parametrize(("value", "expected"), [(None, 4), ("0", 0), ("8", 8)])
def test_front_pre(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("SGLANG_ERGO_FRONT_PRE", raising=False)
    else:
        monkeypatch.setenv("SGLANG_ERGO_FRONT_PRE", value)
    assert _front_pre() == expected


@pytest.mark.parametrize("value", ["x", "-1", "9"])
def test_front_pre_rejects_invalid_value(monkeypatch, value):
    monkeypatch.setenv("SGLANG_ERGO_FRONT_PRE", value)
    with pytest.raises(ValueError, match="must be an integer from 0 to 8"):
        _front_pre()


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
