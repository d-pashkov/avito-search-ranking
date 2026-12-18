import math

import numpy as np
import pandas as pd
import pytest

from ranking.metrics import (
    ndcg_at_10,
    prepare_ndcg,
)


@pytest.fixture
def frame():

    return pd.DataFrame(
        {
            "search_id": ["A", "A", "B", "B"] + ["C"] * 11,
            "item_id": ["10", "2", "2", "7"] + [str(i) for i in range(31, 42)],
            "target": [1, 3, 0, 0] + [0] * 10 + [3],
            "pctr": [0.50, 0.50, 0.60, 0.40]
            + [
                i / 100
                for i in range(95, 44, -5)
            ],
        }
    )


def test_ndcg_by_search(frame):

    prepared = prepare_ndcg(frame)
    scores = frame["pctr"].to_numpy(dtype=np.float64)

    result = ndcg_at_10(prepared, scores)
    by_search, mean = result

    discount = 1 / math.log2(3)
    expected = (1 + 3 * discount) / (3 + discount)

    first, last = prepared.groups
    assert first.search_id == "A"
    assert (first.start, first.stop) == (0, 2)
    assert first.idcg == pytest.approx(3 + discount)
    assert last.search_id == "C"
    assert (last.start, last.stop) == (4, 15)
    assert last.idcg == 3.0
    assert result.by_search is by_search
    assert result.mean == mean

    assert by_search["search_id"].tolist() == ["A", "C"]
    assert by_search["ndcg"].tolist() == pytest.approx(
        [expected, 0.0],
        abs=1e-12,
        rel=0,
    )
    assert mean == pytest.approx(
        expected / 2,
        abs=1e-12,
        rel=0,
    )


def test_tie_at_tenth_place(frame):

    prepared = prepare_ndcg(frame)

    scores = frame["pctr"].to_numpy(dtype=np.float64, copy=True)

    scores[-1] = 0.50

    tied, _ = ndcg_at_10(prepared, scores)

    assert tied.set_index("search_id").at["C", "ndcg"] == 0.0

    scores[-1] = 0.51

    updated, _ = ndcg_at_10(prepared, scores)

    assert updated.set_index("search_id").at["C", "ndcg"] == pytest.approx(
        1 / math.log2(11),
        abs=1e-12,
        rel=0,
    )


def test_search_without_actions(frame):

    scores = frame["pctr"].to_numpy(dtype=np.float64)
    prepared = prepare_ndcg(frame.iloc[2:4])

    by_search, mean = ndcg_at_10(prepared, scores[2:4])

    assert prepared.target.tolist() == [0, 0]
    assert prepared.groups == []
    assert by_search.empty
    assert by_search.columns.tolist() == ["search_id", "ndcg"]
    assert mean is None


def test_open_without_contact():

    frame = pd.DataFrame(
        {
            "search_id": ["A", "A"],
            "item_id": ["10", "2"],
            "target": [0, 1],
        }
    )

    prepared = prepare_ndcg(frame)

    _, first = ndcg_at_10(prepared, np.array([0.0, 1.0]))
    _, second = ndcg_at_10(prepared, np.array([1.0, 0.0]))

    assert first == 1.0
    assert second == pytest.approx(
        1 / math.log2(3),
        abs=1e-12,
        rel=0,
    )


@pytest.mark.parametrize("target", [[1] * 10 + [3], [3] * 11])
def test_ideal_uses_best_ten_actions(target):

    frame = pd.DataFrame(
        {
            "search_id": "A",
            "item_id": [f"{i:02}" for i in range(11)],
            "target": target,
        }
    )

    _, mean = ndcg_at_10(prepare_ndcg(frame), np.zeros(11))

    def dcg(labels):

        return math.fsum(
            label / math.log2(i + 2)
            for i, label in enumerate(labels[:10])
        )

    expected = dcg(target) / dcg(sorted(target, reverse=True))
    assert mean == pytest.approx(
        expected,
        abs=1e-12,
        rel=0,
    )


def test_invalid_target_before_conversion(frame):

    with pytest.raises(ValueError):
        prepare_ndcg(frame.assign(target=1.5))


def test_scores_must_be_one_dimensional(frame):

    prepared = prepare_ndcg(frame.iloc[2:4])

    with pytest.raises(ValueError):
        ndcg_at_10(prepared, np.zeros((2, 1)))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_score_in_skipped_search(
        frame,
        invalid
):

    prepared = prepare_ndcg(frame)

    scores = frame["pctr"].to_numpy(dtype=np.float64, copy=True)

    scores[2] = invalid

    with pytest.raises(ValueError):
        ndcg_at_10(prepared, scores)


@pytest.mark.parametrize("positions", [[1, 0, 2, 3], [0, 2, 1, 3], [0, 0]])
def test_unordered_pairs_are_rejected(
        frame,
        positions
):

    with pytest.raises(ValueError):
        prepare_ndcg(frame.iloc[positions])


@pytest.mark.parametrize("column", ["search_id", "item_id"])
@pytest.mark.parametrize("value", [1, "", None])
def test_invalid_ids_before_grouping(
        frame,
        column,
        value
):

    invalid = frame.iloc[:1].copy()
    invalid[column] = value

    with pytest.raises(ValueError, match=column):
        prepare_ndcg(invalid)
