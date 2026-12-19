import numpy as np

from ranking.text import (
    bm25_scores,
    tfidf_scores,
)


CATEGORICAL_FEATURES = ("category", "location_id")
BASE_FEATURES = ("pctr", "price", "item_age_days", *CATEGORICAL_FEATURES)


HISTORY_FEATURES = (
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
)

RANKING_COLUMNS = (*BASE_FEATURES, *HISTORY_FEATURES, "query", "title")


def build_features(frame):

    features = frame.loc[:, list(BASE_FEATURES)].copy()

    for column in CATEGORICAL_FEATURES:
        features[column] = (
            features[column]
            .astype("Int64")
            .astype("string")
            .fillna("__missing__")
        )

    return features


def build_ranking_features(
        frame,
        text_model
):

    features = build_features(frame)
    groups = frame.groupby("search_id", sort=False)[["price", "pctr"]]
    positions = groups.rank(pct=True)
    medians = groups.transform("median")

    features["price_position"] = positions["price"]
    features["pctr_position"] = positions["pctr"]

    features["price_gap"] = np.log1p(frame["price"]) - np.log1p(
        medians["price"]
    )

    features["pctr_gap"] = frame["pctr"] - medians["pctr"]
    del positions, medians

    for column in HISTORY_FEATURES:
        features[column] = frame[column]

    queries = frame["query"].fillna("").to_numpy()
    titles = frame["title"].fillna("").to_numpy()

    features["tfidf"] = tfidf_scores(
        queries,
        titles,
        text_model.encoder,
    )

    features["bm25"] = bm25_scores(
        queries,
        titles,
        text_model,
    )

    return features
