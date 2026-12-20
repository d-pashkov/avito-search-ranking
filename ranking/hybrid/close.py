import sys
from pathlib import Path

import duckdb
import numpy as np

from ranking.data import search_starts
from ranking.hybrid.semantic import matrix
from ranking.hybrid.source import days


def title_center(
        vectors,
        training_ids
):

    indexes = np.unique(training_ids)
    indexes = indexes[indexes >= 0]
    if not len(indexes):
        return np.zeros(vectors.shape[1], dtype=np.float32)

    generator = np.random.default_rng(19)

    sample = generator.choice(
        indexes,
        size=min(60000, len(indexes)),
        replace=False,
    )

    return vectors[sample].mean(axis=0, dtype=np.float32)


def similarity_bonus(
        scores,
        vectors,
        ids,
        center
):

    block = vectors[ids].astype(np.float32) - center
    block[ids < 0] = 0

    block /= np.linalg.norm(
        block,
        axis=2,
        keepdims=True,
    ).clip(min=1e-6)

    best = scores.astype(np.float32).argmax(axis=1)
    rows = np.arange(len(scores))

    similar = (
        block
        @ block.transpose(
            0,
            2,
            1,
        )
    )[rows, best]

    similar[rows, best] = 0

    return (
        np.clip(
            (similar - 0.6) / 0.4,
            0,
            1,
        )
        * 0.25
    )


def refine(
        frame,
        scores,
        vectors,
        ids,
        center
):

    if (
        frame.empty or
        scores.shape != (len(frame),) or
        ids.shape != scores.shape
    ):
        raise ValueError(
            "Title vectors and scores must match the candidate rows"
        )

    starts = search_starts(frame)
    sizes = np.diff(starts, append=len(scores))
    assert np.isfinite(scores).all()
    assert ids.min() >= -1 and ids.max() < len(vectors)

    bonus = np.full(
        len(scores),
        np.nan,
        dtype=np.float32,
    )

    for count in np.unique(sizes):
        matches = starts[sizes == count]
        batch = max(1, 9000 // count)

        for start in range(0, len(matches), batch):
            group = matches[start : start + batch, None] + np.arange(count)

            bonus[group] = similarity_bonus(
                scores[group],
                vectors,
                ids[group],
                center,
            )

    assert (
        np.isfinite(bonus).all()
        and (bonus >= 0).all()
        and (bonus <= 0.25).all()
    )

    return scores + bonus


def apply(
        stage,
        source,
        output
):

    cutoff = min(days(stage)[1])

    valid = duckdb.execute(
        """
        SELECT search_id, item_id, file_row_number
        FROM read_parquet('split.parquet', file_row_number = true)
        WHERE day >= ?
        ORDER BY file_row_number
        """,
        [cutoff],
    ).df()

    vectors, ids = matrix("t")
    first = len(ids) - len(valid)
    positions = valid.pop("file_row_number").to_numpy()

    if first <= 0 or not np.array_equal(positions, np.arange(first, len(ids))):
        raise ValueError("Candidate rows are not aligned with title vectors")

    center = title_center(vectors, ids[:first])

    result = refine(
        frame=valid,
        scores=np.load(source),
        vectors=vectors,
        ids=ids[first:],
        center=center,
    )

    with output.open("xb") as file:
        np.save(file, result)


if __name__ == "__main__":
    apply(
        stage=sys.argv[1],
        source=Path(sys.argv[2]),
        output=Path(sys.argv[3]),
    )
