import json
import math

import duckdb
import numpy as np
import pandas as pd
import pytest

from ranking.data import (
    PAIR_KEYS,
    load_test_days,
)
from ranking.ensemble import standardize_scores
from ranking.features import (
    HISTORY_FEATURES,
    build_ranking_features,
)
from ranking.text import fit_text
from scripts import (
    run_features,
    run_ranking,
)


def impressions(days):

    rows = []

    for day in days:
        for index, title in enumerate(
            ["стол дуб", "стол дуб", "стол белый", "стол синий"]
        ):
            rows.append(
                {
                    "search_id": f"00{day}",
                    "item_id": ["01", "10", "2", "3"][index],
                    "day": day,
                    "query": "стол",
                    "title": title,
                    "price": [0, 3, 3, 15][index],
                    "pctr": [0.8, 0.1, 0.2, 0.4][index],
                    "item_age_days": index,
                    "category": 10,
                    "location_id": day,
                    "target": [0, 1, 3, 0][index],
                    **{
                        name: index + i
                        for i, name in enumerate(HISTORY_FEATURES)
                    },
                }
            )

    return pd.DataFrame(rows)


def test_feature_comparison(
        tmp_path,
        monkeypatch
):

    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "data"
    folder.mkdir()
    frame = impressions([0, 1, 3])
    frame.iloc[::-1].to_csv(folder / "train.csv.gz", index=False)

    output = run_features.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["train_rows"] == 8
    assert summary["prediction_trees"] == 80
    assert list(summary["results"]) == [
        "b2",
        "tfidf",
        "relative",
        "history",
        "bm25",
    ]

    table = pd.read_csv(
        output / "by_search.csv", dtype={"search_id": "string"}
    )

    assert table["search_id"].tolist() == ["003"]
    discounts = 1 / np.log2(np.arange(2, 6))
    labels = np.array([0, 1, 3, 0])
    ideal = 3 + discounts[1]

    for name, result in summary["results"].items():
        scores = np.load(output / f"{name}.npy")
        order = sorted(range(4), key=lambda i: (-scores[i], i))
        expected = labels[order] @ discounts / ideal
        assert table[name].iat[0] == pytest.approx(expected)
        assert result["ndcg_at_10"] == pytest.approx(expected)
        assert result["parameters"]["iterations"] == 200
        assert result["parameters"]["loss_function"] == "PairLogit"

    assert summary["results"]["tfidf"]["features"] == [
        *summary["results"]["b2"]["features"],
        "tfidf",
    ]


def test_text_corpus_and_query_features():

    train = impressions([0, 1])
    train.loc[4, "title"] = "стол чёрный"
    text = fit_text(train)
    assert text.documents == 5
    assert text.counts["дуб"] == 2
    assert text.counts["черный"] == 1
    assert text.average_length == 2
    assert "дуб" not in text.encoder.vocabulary_
    assert "сто" in text.encoder.vocabulary_

    test = impressions([8, 9]).drop(columns="target")
    test.loc[0, "title"] = "стол"
    test.loc[1, "query"] = "Дуб дуб"
    test.loc[1, "title"] = "стол[скрыто]дуб"
    test.loc[2, "query"] = None
    test.loc[3, "title"] = None
    test.loc[4:, "price"] = 100000
    test.loc[4:, "query"] = "незнакомый"
    test.loc[4:, "title"] = "незнакомый"

    features = build_ranking_features(test, text)
    assert features.shape == (8, 21)
    assert features.loc[0, "tfidf"] == pytest.approx(1)
    assert features.loc[1, "bm25"] == pytest.approx(math.log(6 / 2.5))
    assert features.loc[2:3, ["tfidf", "bm25"]].eq(0).all().all()
    assert features.loc[4:, "tfidf"].eq(0).all()
    assert features.loc[0, "location_id"] == "8"
    assert features.loc[0, "price_gap"] == pytest.approx(-math.log(4))
    assert features.loc[1, "pctr_gap"] == pytest.approx(-0.2)
    assert features.loc[:3, "price_position"].tolist() == [
        0.25,
        0.625,
        0.625,
        1,
    ]
    assert features.loc[:3, "pctr_position"].tolist() == [1, 0.25, 0.5, 0.75]

    pd.testing.assert_frame_equal(
        features[list(HISTORY_FEATURES)], test[list(HISTORY_FEATURES)]
    )

    pd.testing.assert_frame_equal(
        features.iloc[:4], build_ranking_features(test.iloc[:4], text)
    )


def test_normalization_per_search():

    scores = standardize_scores(["A", "B", "A", "C", "C"], [2, 7, 6, 9, 9])
    np.testing.assert_array_equal(scores, [-1, 0, 1, 0, 0])


def test_reject_search_spanning_test_days():

    test = impressions(range(8, 13))
    test.loc[0, "day"] = 9

    with duckdb.connect() as db:
        db.register("test", test)

        with pytest.raises(ValueError, match="one day per search"):
            list(load_test_days(db, ["price"]))


@pytest.fixture
def data(
        tmp_path,
        monkeypatch
):

    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "data"
    folder.mkdir()
    train = impressions(range(5))
    train.to_csv(folder / "train.csv.gz", index=False)
    test = impressions(range(8, 13)).drop(columns="target").iloc[::-1]
    test.to_csv(folder / "test.csv.gz", index=False)

    test[PAIR_KEYS].iloc[::-1].assign(score=0).to_csv(
        folder / "sample_submission.csv", index=False
    )

    (folder / "pack_submission.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "Path(sys.argv[5]).write_bytes(Path(sys.argv[1]).read_bytes())\n"
    )

    return folder


def test_future_answers_only_change_evaluation(data):

    first = run_ranking.main("tune", data)
    train = impressions(range(5))
    train.loc[train.day == 3, "target"] = [3, 0, 0, 1]
    train.to_csv(data / "train.csv.gz", index=False)
    second = run_ranking.main("tune", data)
    assert (first / "predictions.csv").read_bytes() == (
        second / "predictions.csv"
    ).read_bytes()
    assert (first / "by_search.csv").read_bytes() != (
        second / "by_search.csv"
    ).read_bytes()
    control = run_ranking.main("control", data)
    report = json.loads((control / "summary.json").read_text())
    assert report["days"] == {
        "train_days": [0, 1, 2],
        "validation_day": 4,
    }
    assert report["active_searches"] == 1


def test_final_training_and_packaging(data):

    folder = run_ranking.main("pack", data)
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["train_rows"] == 20
    assert summary["test_searches"] == 5
    assert summary["prediction_trees"] == 280
    assert [
        (p["random_seed"], p["iterations"])
        for p in summary["parameters"]
    ] == [(42, 360), (17, 280), (103, 280)]
    assert all(
        p["loss_function"] == "QueryRMSE"
        for p in summary["parameters"]
    )
    packed = folder / "submission-top10.txt"
    assert packed.read_bytes() == (folder / "submission.csv").read_bytes()
    submission = pd.read_csv(packed, dtype=dict.fromkeys(PAIR_KEYS, "str"))

    pd.testing.assert_frame_equal(
        submission[PAIR_KEYS], impressions(range(8, 13))[PAIR_KEYS]
    )

    assert np.isfinite(submission["score"]).all()
    assert submission.groupby("search_id")["score"].nunique().min() > 1
