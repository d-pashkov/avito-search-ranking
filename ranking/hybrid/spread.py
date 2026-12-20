import sys
from pathlib import Path

import numpy as np

from ranking.hybrid.fit import (
    normalize,
    split,
)


def adjust(
        scores,
        predictions,
        starts,
        sizes
):

    assert scores.ndim == 1 and predictions.shape == (len(scores), 3)
    assert np.isfinite(scores).all() and np.isfinite(predictions).all()
    assert sizes.sum() == len(scores) and (sizes > 0).all()
    np.testing.assert_array_equal(starts, np.r_[0, sizes.cumsum()[:-1]])

    columns = [
        normalize(
            raw[:, None].astype(float),
            starts,
            sizes,
        )[:, 0]
        for raw in predictions.T
    ]

    spread = np.std(np.column_stack(columns), axis=1)

    return scores - 0.15 * spread


def apply(stage):

    ctx = split(stage)

    scores = adjust(
        scores=np.load("price_close.npy"),
        predictions=np.load("base_trees.npy"),
        starts=ctx["valid_starts"],
        sizes=ctx["valid_sizes"],
    )

    if not np.isfinite(scores).all():
        raise ValueError("Non-finite spread scores")

    with Path("spread.npy").open("xb") as file:
        np.save(file, scores)


if __name__ == "__main__":
    apply(sys.argv[1])
