import pytest

from sgl_amd_mono.ergo.gfx950.accept import _check_shape


@pytest.mark.parametrize(
    ("slots", "bs"), [(5, 1), (5, 8), (7, 1), (7, 8), (9, 1), (9, 8)]
)
def test_accept_shape_supported(slots, bs):
    _check_shape(slots, bs * slots, bs)


@pytest.mark.parametrize(
    ("slots", "num_rows", "bs"),
    [(1, 1, 1), (10, 10, 1), (5, 4, 1), (5, 45, 9)],
)
def test_accept_shape_rejects_unsupported(slots, num_rows, bs):
    with pytest.raises(AssertionError):
        _check_shape(slots, num_rows, bs)
