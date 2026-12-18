import math

import duckdb
import numpy as np
import pandas as pd
import pytest

from ranking.experiment import (
    load_split,
    make_split,
)
from ranking.metrics import ndcg_at_10


@pytest.fixture
def db():

    with duckdb.connect() as connection:
        connection.execute("""
            CREATE TABLE train AS
            SELECT * FROM (VALUES
                ('A', '2',  0, 0.2, 3),
                ('B', '2',  1, 0.9, 1),
                ('A', '10', 0, 0.6, 0),
                ('G', '9',  2, 0.8, 3),
                ('C', '2',  3, 0.5, 3),
                ('D', '7',  3, 0.1, 0),
                ('C', '10', 3, 0.5, 0),
                ('R', '8',  4, 0.7, 3)
            ) AS t(search_id, item_id, day, pctr, target)
        """)

        yield connection


def test_split_calendar():

    tune = make_split("tune")
    control = make_split("control")

    assert tune.train_days == (0, 1)
    assert tune.validation_day == 3
    assert control.train_days == (0, 1, 2)
    assert control.validation_day == 4

    with pytest.raises(ValueError):
        make_split("final")


def test_tune_rows_and_targets(db):

    db.execute("""
        INSERT INTO train VALUES
            ('K', '01', 1, 0.5, 0),
            ('K', '02', 1, 0.3, 0)
    """)

    run = load_split(db, stage="tune")

    assert run.split == make_split("tune")
    assert run.train.to_dict("list") == {
        "search_id": ["A", "A", "B", "K", "K"],
        "item_id": ["10", "2", "2", "01", "02"],
        "pctr": [0.6, 0.2, 0.9, 0.5, 0.3],
    }
    assert run.train_target.index.equals(run.train.index)
    assert run.train_target.tolist() == [0, 3, 1, 0, 0]
    np.testing.assert_array_equal(run.train_starts, [0, 2, 3])

    assert run.validation.to_dict("list") == {
        "search_id": ["C", "C", "D"],
        "item_id": ["10", "2", "7"],
        "pctr": [0.5, 0.5, 0.1],
    }
    assert run.evaluation.target.tolist() == [0, 3, 0]
    assert run.evaluation.groups == [("C", 0, 2, 3.0)]


def test_control_orders_all_training_days_together(db):

    db.execute("UPDATE train SET search_id = 'Z' WHERE search_id = 'A'")

    run = load_split(db, stage="control")

    assert run.split == make_split("control")
    assert run.train["search_id"].tolist() == ["B", "G", "Z", "Z"]
    assert run.train_target.tolist() == [1, 3, 0, 3]
    assert run.validation.to_dict("list") == {
        "search_id": ["R"],
        "item_id": ["8"],
        "pctr": [0.7],
    }
    assert run.evaluation.target.tolist() == [3]
    assert run.evaluation.groups == [("R", 0, 1, 3.0)]


def test_future_targets_only_affect_evaluation(db):

    db.execute("UPDATE train SET pctr = 0.3 WHERE search_id = 'D'")

    before = load_split(db, stage="tune")
    scores = before.validation["pctr"].to_numpy(dtype=np.float64, copy=True)
    first = ndcg_at_10(prepared=before.evaluation, scores=scores)
    np.testing.assert_array_equal(scores, [0.5, 0.5, 0.3])

    db.execute("""
        UPDATE train
        SET target = CASE
            WHEN day = 2 THEN NULL
            WHEN day = 4 THEN 1
            WHEN item_id = '10' THEN 3
            ELSE 0
        END
        WHERE day >= 2
    """)

    after = load_split(db, stage="tune")
    new_scores = after.validation["pctr"].to_numpy(dtype=np.float64)
    second = ndcg_at_10(prepared=after.evaluation, scores=new_scores)

    pd.testing.assert_frame_equal(
        before.train,
        after.train,
        check_exact=True,
    )

    pd.testing.assert_series_equal(
        before.train_target,
        after.train_target,
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        before.validation,
        after.validation,
        check_exact=True,
    )

    np.testing.assert_array_equal(scores, new_scores)

    assert first.mean == pytest.approx(1 / math.log2(3))
    assert second.mean == pytest.approx(1.0)


@pytest.mark.parametrize(
    "search_id, day",
    [("C", 2), ("C", None), ("E", None), ("R", 5)],
)
def test_invalid_search_day_before_filtering(
        db,
        search_id,
        day
):

    db.execute(
        "INSERT INTO train VALUES (?, '7', ?, 0.3, 1)", [search_id, day]
    )

    with pytest.raises(ValueError, match="day per search"):
        load_split(db, stage="tune")


@pytest.mark.parametrize("day", [1, 3])
def test_only_selected_days_are_required(
        db,
        day
):

    db.execute("DELETE FROM train WHERE day IN (2, 4)")
    load_split(db, stage="tune")

    db.execute("DELETE FROM train WHERE day = ?", [day])

    with pytest.raises(ValueError, match=f"Missing days.*{day}"):
        load_split(db, stage="tune")


@pytest.mark.parametrize("target", [2, None])
def test_invalid_training_target(
        db,
        target
):

    db.execute("UPDATE train SET target = ? WHERE day = 1", [target])

    with pytest.raises(ValueError, match="target"):
        load_split(db, stage="tune")


@pytest.mark.parametrize("item_id", ["2", ""])
def test_invalid_training_pair(
        db,
        item_id
):

    db.execute("INSERT INTO train VALUES ('B', ?, 1, 0.4, 1)", [item_id])

    with pytest.raises(ValueError, match="item_id"):
        load_split(db, stage="tune")


@pytest.mark.parametrize("column", ["search_id", "item_id"])
def test_numeric_training_ids_are_rejected(
        db,
        column
):

    db.execute(
        f"ALTER TABLE train ALTER {column} TYPE INTEGER USING ascii({column})"
    )

    with pytest.raises(ValueError, match=column):
        load_split(db, stage="tune")
