from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ranking.data import (
    load_labeled_days,
    search_starts,
    validate_pair_order,
    validate_target,
)

K = 10

DISCOUNTS = 1 / np.log2(np.arange(2, K + 2))

DISCOUNT_PREFIX_SUMS = np.r_[0, DISCOUNTS.cumsum()]


class SearchGroup(NamedTuple):
    search_id: str
    start: int
    stop: int
    idcg: float


class NDCGData(NamedTuple):
    target: NDArray[np.int64]
    groups: list[SearchGroup]


class NDCGResult(NamedTuple):
    by_search: pd.DataFrame
    mean: float | None


def prepare_ndcg(
        frame: pd.DataFrame
) -> NDCGData:

    return _build_ndcg(frame, search_starts(frame))


def load_evaluation_day(
        db,
        day,
        *,
        feature_columns=None
):

    frame = load_labeled_days(
        db,
        days=[day],
        feature_columns=feature_columns,
    )

    starts = np.flatnonzero(validate_pair_order(frame))
    evaluation = _build_ndcg(frame, starts)
    frame.pop("target")

    return frame, evaluation


def _build_ndcg(
        frame,
        starts
):

    labels = frame["target"]
    validate_target(labels)
    target = labels.to_numpy(dtype=np.int64)

    if not starts.size:
        return NDCGData(target, [])

    stops = np.r_[starts[1:], target.size]

    contact_counts = np.add.reduceat(target == 3, starts)
    action_counts = np.add.reduceat(target > 0, starts)

    idcg = (
        DISCOUNT_PREFIX_SUMS[np.minimum(action_counts, K)]
        + 2 * DISCOUNT_PREFIX_SUMS[np.minimum(contact_counts, K)]
    )

    active = action_counts > 0
    active_starts = starts[active]

    rows = zip(
        np.asarray(frame["search_id"])[active_starts].tolist(),
        active_starts.tolist(),
        stops[active].tolist(),
        idcg[active].tolist(),
        strict=True,
    )

    groups = [SearchGroup(*row) for row in rows]

    return NDCGData(target, groups)


def ndcg_at_10(
        prepared: NDCGData,
        scores: NDArray[np.float64]
) -> NDCGResult:

    if scores.shape != prepared.target.shape:
        raise ValueError("Expected one score per impression")

    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")

    results = []

    for search_id, start, stop, idcg in prepared.groups:
        labels = prepared.target[start:stop]

        order = np.argsort(-scores[start:stop], kind="stable")[:K]

        top_labels = labels[order]
        dcg = top_labels @ DISCOUNTS[: len(top_labels)]
        results.append((search_id, dcg / idcg))

    by_search = pd.DataFrame(results, columns=["search_id", "ndcg"])

    mean = float(by_search["ndcg"].to_numpy().mean()) if results else None

    return NDCGResult(by_search, mean)
