import math
from unittest.mock import Mock

import duckdb
import numpy as np
import pandas as pd
import pytest
from catboost import (
    CatBoostRegressor,
    Pool,
)

from ranking.data import load_labeled_days
from ranking.experiment import (
    load_split,
    select_trees,
)
from ranking.features import (
    BASE_FEATURES,
    CATEGORICAL_FEATURES,
    build_features,
)
from ranking.metrics import prepare_ndcg
from ranking.models import fit_model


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


@pytest.mark.parametrize(
    "columns, reason",
    [
        ((), "non-empty"),
        (("pctr", "PCTR"), "unique"),
        (("pctr", "TARGET"), "target"),
        (["day"], "day"),
        (["search_id"], "search_id"),
        (["Item_ID"], "item_id"),
    ],
)
def test_invalid_features(
        db,
        columns,
        reason
):

    with pytest.raises(ValueError, match=reason):
        load_labeled_days(
            db,
            days=(0, 1),
            feature_columns=columns,
        )


def test_features_preserve_rows_and_numeric_values():

    frame = pd.DataFrame(
        {
            "location_id": [11.0, np.nan],
            "category": [None, 7],
            "price": [3_000_000_000, 0],
            "target": [3, 1],
            "item_age_days": [np.nan, 2],
            "pctr": [0.2, 0.6],
            "search_id": ["B", "A"],
        },
        index=[8, 3],
    )

    original = frame.copy()
    features = build_features(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert features.index.equals(frame.index)
    assert features.columns.tolist() == [
        "pctr",
        "price",
        "item_age_days",
        "category",
        "location_id",
    ]
    assert features["category"].tolist() == ["__missing__", "7"]
    assert features["location_id"].tolist() == ["11", "__missing__"]

    for column in ("pctr", "price", "item_age_days"):
        pd.testing.assert_series_equal(features[column], frame[column])


def test_regression_with_changed_future_targets(db):

    run = load_split(
        db,
        stage="tune",
        feature_columns=BASE_FEATURES,
    )

    train = build_features(run.train)
    valid = build_features(run.validation)

    assert "target" not in run.train and "target" not in run.validation
    assert train["price"].tolist() == [100, 900, 0, 200]
    assert run.train_target.tolist() == [0, 3, 1, 0]
    assert valid["location_id"].tolist() == ["12", "11", "99"]
    assert train.iloc[1].equals(valid.iloc[1])

    with pytest.raises(ValueError, match="index"):
        fit_model(features=train.iloc[::-1], target=run.train_target)

    model = fit_model(
        features=train,
        target=run.train_target,
        iterations=45,
    )

    pool = Pool(data=valid, cat_features=list(CATEGORICAL_FEATURES))

    choice = select_trees(
        model=model,
        validation=pool,
        evaluation=run.evaluation,
    )

    assert model.tree_count_ == 45
    assert model.get_cat_feature_indices() == [3, 4]
    assert choice.history["trees"].tolist() == [20, 40, 45]
    assert choice.trees == 20
    assert choice.result.by_search.to_dict("list") == {
        "search_id": ["C"],
        "ndcg": [1.0],
    }

    fixed = model.predict(
        pool,
        ntree_end=20,
        thread_count=4,
    )

    expected = math.sqrt(
        (fixed[0] ** 2 + (fixed[1] - 3) ** 2 + fixed[2] ** 2) / 3
    )

    assert choice.history["rmse"].iat[0] == pytest.approx(expected)

    db.execute("""
        UPDATE train
        SET target = CASE WHEN item_id = '10' THEN 3 ELSE 0 END
        WHERE search_id = 'C'
    """)

    changed = load_split(
        db,
        stage="tune",
        feature_columns=BASE_FEATURES,
    )

    new_train = build_features(changed.train)
    new_valid = build_features(changed.validation)

    pd.testing.assert_frame_equal(
        train,
        new_train,
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        valid,
        new_valid,
        check_exact=True,
    )

    pd.testing.assert_series_equal(run.train_target, changed.train_target)

    reference = CatBoostRegressor(**model.get_params())

    reference.fit(
        new_train,
        changed.train_target,
        cat_features=list(CATEGORICAL_FEATURES),
    )

    new_pool = Pool(data=new_valid, cat_features=list(CATEGORICAL_FEATURES))

    new_fixed = reference.predict(
        new_pool,
        ntree_end=20,
        thread_count=4,
    )

    np.testing.assert_allclose(
        fixed,
        new_fixed,
        rtol=0,
        atol=1e-12,
    )

    after = select_trees(
        model=reference,
        validation=new_pool,
        evaluation=changed.evaluation,
    )

    assert after.result.mean == pytest.approx(1 / math.log2(3))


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


def test_regression_report(
        db,
        run_report
):

    db.execute("""
        INSERT INTO train VALUES
            ('E', '10', 3, 0.5, 3,   0,  2, 7, 12),
            ('E', '2',  3, 0.5, 1, 900, 30, 7, 12),
            ('E', '3',  3, 0.5, 0, 900,  2, 7, 11)
    """)

    summary, history, scores = run_report(db, "b1")

    assert summary["variant"] == "b1"
    assert summary["parameters"]["loss_function"] == "RMSE"
    assert summary["source_rows"] == summary["train_rows"] == 4
    assert history.columns.tolist() == ["ndcg_at_10", "rmse"]

    second_place = 1 / math.log2(3)
    expected_e = (3 * second_place + 0.5) / (3 + second_place)

    assert scores["search_id"].tolist() == ["C", "E"]
    assert scores["pctr"].tolist() == pytest.approx([second_place, 1])
    assert scores["b1"].tolist() == pytest.approx([1, expected_e])
    assert summary["active_searches"] == len(scores)
    assert history.index.tolist() == list(range(20, 201, 20))
    assert summary["selected_trees"] == history["ndcg_at_10"].idxmax() == 20
    assert summary["b1"] == pytest.approx(history["ndcg_at_10"].max())
    assert summary["b1"] == pytest.approx(scores["b1"].mean())
    assert summary["pctr"] == pytest.approx(scores["pctr"].mean())
    assert summary["delta"] == pytest.approx(
        (scores["b1"] - scores["pctr"]).mean()
    )
    assert 0 < summary["predict_seconds"] <= summary["elapsed_seconds"]
