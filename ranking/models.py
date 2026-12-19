import numpy as np
from catboost import (
    CatBoostRanker,
    CatBoostRegressor,
    Pool,
)

from ranking.features import CATEGORICAL_FEATURES


def select_pair_rows(
        features,
        target,
        starts
):

    labels = target.to_numpy()

    lowest = np.minimum.reduceat(labels, starts)
    highest = np.maximum.reduceat(labels, starts)
    keep = lowest != highest

    if not keep.any():
        raise ValueError(
            "No searches with different targets for pairwise training"
        )

    sizes = np.diff(starts, append=labels.size).astype(np.intp, copy=False)
    rows = np.repeat(keep, sizes)
    group_id = np.repeat(np.flatnonzero(keep), sizes[keep])

    return features.iloc[rows], target.iloc[rows], group_id


def fit_model(
        features,
        target,
        *,
        group_id=None,
        iterations=200
):

    if not features.index.equals(target.index):
        raise ValueError("Features and target must have the same index")

    train = Pool(
        data=features,
        label=target,
        group_id=group_id,
        cat_features=list(CATEGORICAL_FEATURES),
    )

    if group_id is None:
        estimator = CatBoostRegressor
        loss = "RMSE"
    else:
        estimator = CatBoostRanker
        loss = "PairLogit"

    model = estimator(
        loss_function=loss,
        iterations=iterations,
        depth=6,
        learning_rate=0.08,
        random_seed=42,
        thread_count=4,
        use_best_model=False,
        verbose=False,
        allow_writing_files=False,
    )

    model.fit(train)

    return model
