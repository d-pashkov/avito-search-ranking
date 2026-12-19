import math
from unittest.mock import Mock

import duckdb
import numpy as np
import pandas as pd
import pytest

from ranking.experiment import (
    load_split,
    select_trees,
)
from ranking.metrics import prepare_ndcg


@pytest.fixture
def db():

    with duckdb.connect() as connection:
        connection.execute("""
            CREATE TABLE train AS
            SELECT * FROM (VALUES
                ('B', '2',  1, 0.9, 1,   0,  1, 7, NULL),
                ('A', '2',  0, 0.5, 3, 900,  2, 7,   11),
                ('A', '10', 0, 0.6, 0, 100,  7, 7,   12),
                ('K', '1',  1, 0.1, 0, 200, 30, 9,   12),
                ('C', '2',  3, 0.5, 3, 900,  2, 7,   11),
                ('C', '10', 3, 0.5, 0, 100,  7, 7,   12),
                ('D', '7',  3, 0.1, 0, 300, 10, 9,   99)
            ) AS t(search_id, item_id, day, pctr, target,
                   price, item_age_days, category, location_id)
        """)

        yield connection


def test_select_by_ndcg_with_a_later_tie(db):

    run = load_split(db, stage="tune")
    model = Mock(tree_count_=10)

    model.staged_predict.return_value = [
        np.array([1.6, 1.4, 0.0]),
        np.array([-0.2, -0.1, 0.0]),
        np.array([0.0, 3.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    ]

    choice = select_trees(
        model,
        run.validation,
        run.evaluation,
        period=3,
    )

    assert model.staged_predict.call_args.kwargs["eval_period"] == 3
    assert choice.history["trees"].tolist() == [3, 6, 9, 10]
    second_place = 1 / math.log2(3)
    assert choice.history["ndcg_at_10"].tolist() == pytest.approx(
        [second_place, 1, 1, second_place]
    )
    assert choice.history["rmse"].tolist() == pytest.approx(
        [math.sqrt(5.12 / 3), math.sqrt(9.65 / 3), 0, math.sqrt(10 / 3)]
    )
    assert choice.trees == 6
    assert choice.result.mean == 1
    assert choice.result.by_search["ndcg"].tolist() == [1.0]


def test_select_before_rounding():

    frame = pd.DataFrame(
        {
            "search_id": ["A"] * 7,
            "item_id": list("1234567"),
            "target": [3, 0, 0, 0, 0, 0, 1],
        }
    )

    model = Mock(tree_count_=40)

    model.staged_predict.return_value = [
        np.array([7, 6, 5, 4, 3, 2, 1]),
        np.array([7, 6, 5, 4, 3, 1, 2]),
    ]

    choice = select_trees(
        model,
        frame,
        prepare_ndcg(frame),
    )

    assert choice.trees == 40


@pytest.mark.parametrize("period", [0, -1, 2.5, True])
def test_invalid_period(
        db,
        period
):

    run = load_split(db, stage="tune")

    with pytest.raises(ValueError, match="period"):
        select_trees(
            None,
            run.validation,
            run.evaluation,
            period=period,
        )


def test_no_active_searches(db):

    run = load_split(db, stage="tune")
    empty = prepare_ndcg(run.validation.assign(target=0))

    with pytest.raises(ValueError, match="actions"):
        select_trees(
            None,
            run.validation,
            empty,
        )
