import duckdb
import pandas as pd
import pytest

from ranking.data import (
    align_pairs,
    load_table,
    search_starts,
    validate_pairs,
)


def csv_bytes(
        *rows: str
) -> bytes:

    return ("\n".join(rows) + "\n").encode("utf-8")


def test_load_string_ids(tmp_path):

    path = tmp_path / "pairs.csv"

    pairs = csv_bytes(
        "search_id,item_id",
        "X,002",
        "X,2",
        "NA,7",
    )

    path.write_bytes(pairs)

    with duckdb.connect() as db:
        load_table(
            db,
            path,
            "pairs",
        )

        rows = db.sql("SELECT * FROM pairs").fetchall()

    assert rows == [("X", "002"), ("X", "2"), ("NA", "7")]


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


@pytest.mark.parametrize(
    "search_ids, expected",
    [
        ([], []),
        (["A"], [0]),
        (["A", "A", "A"], [0]),
        (["A", "B", "C"], [0, 1, 2]),
        (["A", "A", "B", "C", "C"], [0, 2, 3]),
    ],
)
def test_search_start_positions(
        search_ids,
        expected
):

    frame = pd.DataFrame(
        {
            "search_id": search_ids,
            "item_id": [
                str(i)
                for i in range(len(search_ids))
            ],
        },
        index=range(10, 10 + len(search_ids)),
    )

    starts = search_starts(frame)

    assert starts.dtype.kind == "i"
    assert starts.tolist() == expected
