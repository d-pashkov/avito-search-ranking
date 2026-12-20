import sys

import duckdb
import numpy as np
import pandas as pd

from ranking.hybrid.blocks import save
from ranking.hybrid.semantic import matrix
from ranking.hybrid.source import days


def basis(
        table,
        ids,
        seed=19
):

    seen = np.unique(ids[ids >= 0])
    if not len(seen):
        raise ValueError("No training title vectors")

    rng = np.random.default_rng(seed)

    take = rng.choice(
        seen,
        min(60000, len(seen)),
        replace=False,
    )

    subset = table[take].astype(np.float32)
    center = subset.mean(axis=0, dtype=np.float64).astype(np.float32)
    proj = subset - center
    cov = proj.T @ proj / len(proj)
    eigen, weights = np.linalg.eigh(cov)
    directions = weights[:, ::-1][:, :24].copy()
    top = np.abs(directions).argmax(axis=0)
    directions *= np.sign(directions[top, np.arange(24)])

    return (
        center,
        directions,
        np.sqrt(np.maximum(eigen[::-1][:24], 0)).clip(1e-5),
    )


def remove(
        matrix,
        weights,
        d
):

    dot = matrix @ weights[:, :d]

    return matrix - dot @ weights[:, :d].T


def cosine(
        left,
        right
):

    a = np.linalg.norm(left, axis=1)
    b = np.linalg.norm(right, axis=1)

    return np.einsum(
        "ij,ij->i",
        left,
        right,
    ) / np.maximum(a * b, 1e-6)


def build(stage):

    raw = duckdb.execute("SELECT search_id,day FROM 'split.parquet'").df()
    day = raw.day.to_numpy()
    training, _ = days(stage)
    train = np.isin(day, training)
    assert day[train].max() + 1 < day[~train].min()
    assert train[0] and not train[-1] and np.all(train[:-1] >= train[1:])
    a, qa = matrix("q")
    b, tb = matrix("t")
    assert len(qa) == len(tb) == len(raw)
    center, w, scale = basis(b, tb[train])
    valid_queries = np.unique(qa[train & (qa >= 0)])
    if not len(valid_queries):
        raise ValueError("No training query vectors")

    mean = a[valid_queries].astype(np.float32).mean(axis=0)

    fields = [
        "cos_center",
        "cos_remove_2",
        "cos_remove_10",
        "cos_filter",
        "cos_whiten",
        "t_uniqueness",
        "q_uniqueness",
        "projection_norm",
    ]

    output = np.zeros((len(raw), len(fields)), dtype=np.float32)
    vectors = np.zeros((len(raw), 12), dtype=np.float32)
    joint = np.zeros_like(vectors)

    for begin in range(0, len(raw), 8000):
        part = slice(begin, begin + 8000)
        q = a[qa[part]].astype(np.float32) - mean
        t = b[tb[part]].astype(np.float32) - center
        qt = q @ w
        tt = t @ w
        vectors[part] = tt[:, :12] / scale[:12]
        joint[part] = vectors[part] * (qt[:, :12] / scale[:12])

        output[part] = np.column_stack(
            [
                cosine(q, t),
                cosine(
                    remove(
                        q,
                        w,
                        2,
                    ),
                    remove(
                        t,
                        w,
                        2,
                    ),
                ),
                cosine(
                    remove(
                        q,
                        w,
                        10,
                    ),
                    remove(
                        t,
                        w,
                        10,
                    ),
                ),
                cosine(qt, tt),
                cosine(qt / scale, tt / scale),
                np.linalg.norm(t, axis=1),
                np.linalg.norm(q, axis=1),
                np.linalg.norm(tt, axis=1),
            ]
        )

    assert np.isfinite(output).all()
    output[(qa < 0) | (tb < 0)] = np.nan
    vectors[tb < 0] = 0
    joint[(qa < 0) | (tb < 0)] = 0
    result = pd.DataFrame(output, columns=fields)

    for field in fields[:3]:
        by = result[field].groupby(raw.search_id, sort=False)
        result[field + "_rank"] = by.rank(pct=True)
        result[field + "_gap"] = result[field] - by.transform("mean")

    save("centered_e5", result.astype(np.float32))

    save(
        "projected_e5",
        pd.DataFrame(vectors, columns=[
            f"principal_{i}"
            for i in range(12)
        ]),
    )

    save(
        "product_e5",
        pd.DataFrame(joint, columns=[f"product_{i}" for i in range(12)]),
    )


if __name__ == "__main__":
    build(sys.argv[1])
