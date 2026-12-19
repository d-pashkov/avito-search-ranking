import pytest

from ranking.hybrid.source import days


def test_hybrid_windows():

    assert days("early") == ([0], [2])
    assert days("tune") == ([0, 1], [3])
    assert days("control") == ([0, 1, 2], [4])
    assert days("pack") == (list(range(5)), list(range(8, 13)))

    with pytest.raises(ValueError):
        days("unknown")
