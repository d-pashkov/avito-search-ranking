import pandas as pd
import pytest

from ranking.data import (
    align_pairs,
    validate_pairs,
)


def test_duplicate_pair():

    frame = pd.DataFrame(
        {
            "search_id": ["A", "A"],
            "item_id": ["2", "2"],
            "target": [0, 3],
        }
    )

    with pytest.raises(ValueError):
        validate_pairs(frame)


def test_scores_follow_pairs():

    reference = pd.DataFrame(
        {
            "search_id": ["A", "A", "B"],
            "item_id": ["2", "7", "2"],
        }
    )

    scores = reference.assign(score=[0.4, 0.7, 0.0])

    result = align_pairs(reference, scores.iloc[::-1])

    assert result.equals(scores)


def test_replaced_pair():

    reference = pd.DataFrame(
        {
            "search_id": ["A", "B"],
            "item_id": ["2", "7"],
        }
    )

    scores = reference.assign(score=[0.4, 0.7])
    scores["item_id"] = ["7", "2"]

    with pytest.raises(ValueError):
        align_pairs(reference, scores)


@pytest.mark.parametrize("column", ["search_id", "item_id"])
@pytest.mark.parametrize("values", [[1, 2], ["1", 2]])
def test_pair_ids_must_be_strings(
        column,
        values
):

    frame = pd.DataFrame(
        {
            "search_id": ["A", "B"],
            "item_id": ["1", "2"],
        }
    )

    frame[column] = values

    with pytest.raises(ValueError, match=column):
        validate_pairs(frame)
