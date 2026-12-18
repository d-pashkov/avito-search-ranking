import gzip
import math

import duckdb
import pandas as pd
import pytest

from ranking.data import (
    align_pairs,
    load_table,
    search_starts,
    validate_pairs,
)
from scripts.check_data import check_data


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


def test_archive(tmp_path):

    train_csv = csv_bytes(
        "search_id,item_id,day,pctr,query,title,target",
        "A,01,0,0.5,phone,case,1",
        "B,01,0,0.7,watch,clock,1",
        "A,2,0,0.4,phone,cable,1",
        "A,10,0,0.4,phone,charger,3",
        "C,04,1,0.1,,radio,0",
        "D,01,2,0.3,bike,pump,1",
    )

    test_csv = csv_bytes(
        "search_id,item_id,day,pctr,query,title",
        "Z,01,8,0.3,phone,",
        "Z,02,8,0.2,phone,case",
    )

    template = csv_bytes(
        "search_id,item_id,score",
        "Z,02,0",
        "Z,01,0",
    )

    (tmp_path / "train.csv.gz").write_bytes(gzip.compress(train_csv))
    (tmp_path / "test.csv.gz").write_bytes(gzip.compress(test_csv))
    (tmp_path / "sample_submission.csv").write_bytes(template)

    tables = check_data(tmp_path)
    train = tables["train"]
    test = tables["test"]

    assert train.loc[0, "opens"] == 3
    assert train.loc[0, "contacts"] == 1
    assert train.loc[0, "active_searches"] == 2
    assert train.loc[1, "active_searches"] == 0
    assert test.loc[8, "impressions"] == 2
    assert "active_searches" not in test

    pctr = tables["pctr"]
    discount = 1 / math.log2(3)
    expected_a = (1 + 3 * discount + 0.5) / (3 + discount + 0.5)

    assert pctr.loc[0, "ndcg_at_10"] == pytest.approx((expected_a + 1) / 2)
    assert pd.isna(pctr.loc[1, "ndcg_at_10"])
    assert pctr.loc["all", "active_searches"] == 3
    assert pctr.loc["all", "ndcg_at_10"] == pytest.approx((expected_a + 2) / 3)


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
