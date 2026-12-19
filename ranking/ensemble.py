import numpy as np
import pandas as pd
from catboost import (
    CatBoostRanker,
    Pool,
)

from ranking.features import (
    CATEGORICAL_FEATURES,
    build_ranking_features,
)
from ranking.models import select_pair_rows
from ranking.text import fit_text


QUERY_MODELS = ((42, 360), (17, 280), (103, 280))
PREDICT_TREES = 280


def standardize_scores(
        search_ids,
        scores
):

    values = pd.Series(np.asarray(scores, dtype=np.float64))
    groups = values.groupby(np.asarray(search_ids), sort=False)
    scale = groups.transform("std", ddof=0).clip(lower=1e-8)

    return ((values - groups.transform("mean")) / scale).to_numpy()


def fit_query_model(
        pool,
        seed,
        iterations
):

    model = CatBoostRanker(
        loss_function="QueryRMSE",
        iterations=iterations,
        depth=6,
        learning_rate=0.08,
        max_ctr_complexity=4,
        random_seed=seed,
        thread_count=4,
        use_best_model=False,
        allow_writing_files=False,
        verbose=False,
    )

    model.fit(pool)

    return model


def fit_ensemble(
        train,
        target,
        starts
):

    if not train.index.equals(target.index):
        raise ValueError("Features and target must have the same index")

    text_model = fit_text(train)
    features = build_ranking_features(train, text_model)

    selected, labels, groups = select_pair_rows(
        features,
        target,
        starts,
    )

    del features

    pool = Pool(
        data=selected,
        label=labels,
        group_id=groups,
        cat_features=list(CATEGORICAL_FEATURES),
        thread_count=4,
    )

    del selected, labels, groups

    models = []

    for seed, iterations in QUERY_MODELS:
        model = fit_query_model(
            pool,
            seed,
            iterations,
        )

        models.append(model)

    return text_model, models


def predict_ensemble(
        frame,
        text_model,
        models
):

    features = build_ranking_features(frame, text_model)

    pool = Pool(
        data=features,
        cat_features=list(CATEGORICAL_FEATURES),
        thread_count=4,
    )

    scores = [
        model.predict(
            pool,
            ntree_end=PREDICT_TREES,
            thread_count=4,
        )
        for model in models
    ]

    return np.mean(scores, axis=0)
