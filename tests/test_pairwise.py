import math

import duckdb
import numpy as np
import pandas as pd
import pytest
from catboost import (
    CatBoostRanker,
    Pool,
)

from ranking.experiment import (
    load_split,
    select_trees,
)
from ranking.features import (
    BASE_FEATURES,
    CATEGORICAL_FEATURES,
    build_features,
)
from ranking.metrics import ndcg_at_10
from ranking.models import (
    fit_model,
    select_pair_rows,
)
from scripts import run_experiment


@pytest.fixture
def db():

    with duckdb.connect() as connection:
        connection.execute("""
            CREATE TABLE train AS
            SELECT * FROM (VALUES
                ('A', '2',  0, 0.5, 1, 200, 3, 7, 11),
                ('A', '10', 0, 0.6, 0, 100, 7, 7, 12),
                ('A', '3',  0, 0.4, 3, 900, 2, 7, 11),
                ('B', '1',  0, 0.9, 1,   0, 1, 7, 11),
                ('B', '2',  0, 0.8, 1, 200, 3, 7, 12),
                ('K', '1',  1, 0.1, 0, 100, 8, 8, 12),
                ('K', '2',  1, 0.7, 0, 300, 6, 8, 11),
                ('M', '1',  1, 0.8, 1, 200, 3, 7, 11),
                ('M', '2',  1, 0.3, 3, 900, 2, 7, 11),
                ('C', '10', 3, 0.5, 0, 100, 7, 7, 12),
                ('C', '2',  3, 0.5, 3, 900, 2, 7, 11),
                ('D', '7',  3, 0.1, 0, 300, 9, 9, 99),
                ('E', '1',  3, 0.7, 1, 100, 7, 7, 12),
                ('E', '2',  3, 0.6, 1, 900, 2, 7, 11)
            ) AS t(search_id, item_id, day, pctr, target,
                   price, item_age_days, category, location_id)
        """)

        yield connection


def move_contact(db):

    db.execute("""
        UPDATE train
        SET target = CASE WHEN item_id = '10' THEN 3 ELSE 0 END
        WHERE search_id = 'C'
    """)


def test_select_complete_searches_with_different_targets(db):

    run = load_split(
        db,
        stage="tune",
        feature_columns=BASE_FEATURES,
    )

    train = build_features(run.train)
    np.testing.assert_array_equal(run.train_starts, [0, 3, 5, 7])

    features, target, groups = select_pair_rows(
        features=train,
        target=run.train_target,
        starts=run.train_starts,
    )

    assert features.index.tolist() == [0, 1, 2, 7, 8]
    assert features["price"].tolist() == [100, 200, 900, 200, 900]
    assert features.index.equals(target.index)
    assert target.tolist() == [0, 1, 3, 1, 3]
    np.testing.assert_array_equal(groups, [0, 0, 0, 3, 3])

    with pytest.raises(ValueError, match="index"):
        fit_model(
            features=features.iloc[::-1],
            target=target,
            group_id=groups,
        )

    changed = run.train_target.copy()
    changed.iloc[-1] = 1

    remaining, _, ids = select_pair_rows(
        features=train,
        target=changed,
        starts=run.train_starts,
    )

    pd.testing.assert_frame_equal(remaining, train.iloc[:3])
    np.testing.assert_array_equal(ids, [0, 0, 0])

    changed.iloc[:3] = 3

    with pytest.raises(ValueError, match="different targets"):
        select_pair_rows(
            features=train,
            target=changed,
            starts=run.train_starts,
        )


def test_adjacent_searches_after_dropping_a_constant_group():

    index = [91, 20, 45, 50, 37, 12, 72, 81]
    features = pd.DataFrame({"price": range(8)}, index=index)
    target = pd.Series([3, 3, 0, 0, 1, 0, 3, 0], index=index)

    selected, labels, groups = select_pair_rows(
        features=features,
        target=target,
        starts=np.array([0, 2, 6]),
    )

    pd.testing.assert_frame_equal(selected, features.iloc[2:])
    pd.testing.assert_series_equal(labels, target.iloc[2:])
    np.testing.assert_array_equal(groups, [1, 1, 1, 1, 2, 2])


def test_pairwise_with_changed_future_targets(db):

    run = load_split(
        db,
        stage="tune",
        feature_columns=BASE_FEATURES,
    )

    train = build_features(run.train)
    valid = build_features(run.validation)

    features, target, groups = select_pair_rows(
        features=train,
        target=run.train_target,
        starts=run.train_starts,
    )

    model = fit_model(
        features=features,
        target=target,
        group_id=groups,
        iterations=45,
    )

    assert isinstance(model, CatBoostRanker)
    assert model.tree_count_ == 45
    assert model.get_cat_feature_indices() == [3, 4]

    pool = Pool(data=valid, cat_features=list(CATEGORICAL_FEATURES))

    choice = select_trees(
        model=model,
        validation=pool,
        evaluation=run.evaluation,
        include_rmse=False,
    )

    assert choice.history["trees"].tolist() == [20, 40, 45]
    assert choice.trees == 20
    assert choice.result.by_search["search_id"].tolist() == ["C", "E"]
    assert choice.result.by_search["ndcg"].tolist() == pytest.approx([1, 1])

    fixed = model.predict(
        pool,
        ntree_end=20,
        thread_count=4,
    )

    assert fixed.shape == (5,)
    reference = CatBoostRanker(**model.get_params())

    reference.fit(
        train.iloc[[0, 1, 2, 7, 8]],
        [0, 1, 3, 1, 3],
        group_id=[0, 0, 0, 3, 3],
        cat_features=list(CATEGORICAL_FEATURES),
    )

    expected = reference.predict(
        pool,
        ntree_end=20,
        thread_count=4,
    )

    np.testing.assert_allclose(
        fixed,
        expected,
        rtol=0,
        atol=1e-12,
    )

    move_contact(db)

    changed = load_split(
        db,
        stage="tune",
        feature_columns=BASE_FEATURES,
    )

    new_train = build_features(changed.train)
    new_valid = build_features(changed.validation)

    new_features, new_target, new_groups = select_pair_rows(
        features=new_train,
        target=changed.train_target,
        starts=changed.train_starts,
    )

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
    np.testing.assert_array_equal(run.train_starts, changed.train_starts)

    pd.testing.assert_frame_equal(
        features,
        new_features,
        check_exact=True,
    )

    pd.testing.assert_series_equal(target, new_target)
    np.testing.assert_array_equal(groups, new_groups)

    again = fit_model(
        features=new_features,
        target=new_target,
        group_id=new_groups,
        iterations=45,
    )

    new_pool = Pool(data=new_valid, cat_features=list(CATEGORICAL_FEATURES))

    new_fixed = again.predict(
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

    after = ndcg_at_10(prepared=changed.evaluation, scores=new_fixed)
    second_place = 1 / math.log2(3)
    assert after.by_search["search_id"].tolist() == ["C", "E"]
    assert after.by_search["ndcg"].tolist() == pytest.approx([second_place, 1])
    assert after.mean == pytest.approx((second_place + 1) / 2)


def test_pairwise_report(
        db,
        run_report
):

    move_contact(db)

    db.execute("""
        INSERT INTO train VALUES
            ('F', '1', 3, 0.3, 3, 200, 1, 7, 11),
            ('F', '2', 3, 0.5, 1, 900, 1, 7, 12)
    """)

    summary, history, scores = run_report(db, "b2")

    assert summary["variant"] == "b2"
    assert summary["parameters"]["loss_function"] == "PairLogit"
    assert summary["source_rows"] == 9
    assert summary["train_rows"] == 5
    assert summary["validation_rows"] == 7
    assert summary["active_searches"] == 3

    second_place = 1 / math.log2(3)
    open_before_contact = (1 + 3 * second_place) / (3 + second_place)
    assert scores["search_id"].tolist() == ["C", "E", "F"]
    assert scores["pctr"].tolist() == pytest.approx(
        [1, 1, open_before_contact]
    )
    assert scores["b2"].tolist() == pytest.approx([second_place, 1, 1])

    assert history.columns.tolist() == ["ndcg_at_10"]
    assert history.index.tolist() == list(range(20, 201, 20))
    ndcg = history["ndcg_at_10"]
    assert ndcg.iloc[0] < summary["b2"]
    assert ndcg.iloc[-1] < summary["b2"]
    assert summary["selected_trees"] == ndcg.idxmax() == 40
    assert summary["b2"] == pytest.approx(ndcg.max())
    assert summary["b2"] == pytest.approx(scores["b2"].mean())
    assert summary["pctr"] == pytest.approx(scores["pctr"].mean())
    assert summary["delta"] == pytest.approx(
        (scores["b2"] - scores["pctr"]).mean()
    )


def test_pairwise_report_rejects_reordered_search_ids(
        db,
        run_report,
        monkeypatch,
        tmp_path
):

    def select_with_reversed_ids(
            *args,
            **kwargs
    ):

        choice = select_trees(*args, **kwargs)
        scores = choice.result.by_search
        scores["search_id"] = scores["search_id"].to_numpy()[::-1]

        return choice

    monkeypatch.setattr(
        run_experiment,
        "select_trees",
        select_with_reversed_ids,
    )

    with pytest.raises(ValueError, match="search IDs"):
        run_report(db, "b2")

    assert not any((tmp_path / "runs").glob("b2-*"))


def test_unknown_variant_before_loading_data(
        tmp_path,
        monkeypatch
):

    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="variant"):
        run_experiment.main("b3")
