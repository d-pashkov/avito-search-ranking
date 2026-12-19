from collections import namedtuple

import numpy as np
import pandas as pd

from ranking.data import (
    available_train_days,
    load_labeled_days,
    validate_pair_order,
    validate_target,
)
from ranking.metrics import (
    load_evaluation_day,
    ndcg_at_10,
)


VALIDATION_DAYS = {
    "tune": 3,
    "control": 4,
}

TimeSplit = namedtuple("TimeSplit", "train_days validation_day")

ExperimentData = namedtuple(
    "ExperimentData",
    "split train train_target train_starts validation evaluation",
)

Selection = namedtuple("Selection", "trees result history")


def make_split(stage):

    if stage not in VALIDATION_DAYS:
        raise ValueError(f"Unknown stage: {stage!r}")

    validation_day = VALIDATION_DAYS[stage]
    train_days = tuple(range(validation_day - 1))

    return TimeSplit(
        train_days=train_days,
        validation_day=validation_day,
    )


def load_split(
        db,
        *,
        stage,
        feature_columns=None
):

    split = make_split(stage)
    required_days = {*split.train_days, split.validation_day}
    missing_days = required_days - available_train_days(db)

    if missing_days:
        raise ValueError(f"Missing days in train: {sorted(missing_days)}")

    train = load_labeled_days(
        db,
        days=split.train_days,
        feature_columns=feature_columns,
    )

    train_starts = np.flatnonzero(validate_pair_order(train))

    train_target = train.pop("target")
    validate_target(train_target)

    validation, evaluation = load_evaluation_day(
        db,
        day=split.validation_day,
        feature_columns=feature_columns,
    )

    return ExperimentData(
        split=split,
        train=train,
        train_target=train_target,
        train_starts=train_starts,
        validation=validation,
        evaluation=evaluation,
    )


def select_trees(
        model,
        validation,
        evaluation,
        *,
        period=20,
        include_rmse=True
):

    if (
        isinstance(period, bool) or
        not isinstance(period, (int, np.integer)) or
        period <= 0
    ):
        raise ValueError("Expected a positive integer evaluation period")

    period = int(period)

    if not evaluation.groups:
        raise ValueError("No searches with actions to evaluate")

    history = []
    best_mean = -np.inf
    best_result = None
    best_trees = None

    predictions = model.staged_predict(
        validation,
        eval_period=period,
        thread_count=4,
    )

    for step, scores in enumerate(predictions, start=1):
        trees = min(step * period, model.tree_count_)
        result = ndcg_at_10(prepared=evaluation, scores=scores)

        if result.mean is None:
            raise ValueError("No searches with actions to evaluate")

        row = {
            "trees": trees,
            "ndcg_at_10": result.mean,
        }

        if include_rmse:
            row["rmse"] = np.sqrt(
                np.mean(np.square(scores - evaluation.target))
            )

        history.append(row)

        if result.mean > best_mean:
            best_mean = result.mean
            best_trees = trees
            best_result = result

    if best_result is None:
        raise ValueError("Model produced no predictions")

    return Selection(
        trees=best_trees,
        result=best_result,
        history=pd.DataFrame(history),
    )
