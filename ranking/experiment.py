from collections import namedtuple

import numpy as np

from ranking.data import (
    available_train_days,
    load_labeled_days,
    validate_pair_order,
    validate_target,
)
from ranking.metrics import (
    load_evaluation_day,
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
