from catboost import (
    CatBoostRanker,
    CatBoostRegressor,
    Pool,
)

from ranking.features import CATEGORICAL_FEATURES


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
