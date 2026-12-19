import pytest

from ranking.hybrid.lexical import (
    columns,
    pair_features,
)
from ranking.hybrid.source import days


def test_hybrid_windows():

    assert days("early") == ([0], [2])
    assert days("tune") == ([0, 1], [3])
    assert days("control") == ([0, 1, 2], [4])
    assert days("pack") == (list(range(5)), list(range(8, 13)))

    with pytest.raises(ValueError):
        days("unknown")


def test_query_words_and_numbers():

    names = " ".join(columns.values()).split()

    row = dict(
        zip(
            names,
            pair_features("Ёлка 12", "елка[скрыто]12 45"),
            strict=True,
        )
    )

    assert row["coverage"] == 1
    assert row["precision"] == pytest.approx(2 / 3)
    assert row["matched_numbers"] == 1
    assert row["extra_numbers"] == 1
    assert row["numbers_exact"] == 0
