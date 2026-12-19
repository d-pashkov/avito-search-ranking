import math

import pandas as pd
import pytest

from ranking.features import (
    HISTORY_FEATURES,
    build_ranking_features,
)
from ranking.text import fit_text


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
