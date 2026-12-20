import duckdb
import numpy as np
import pandas as pd
from catboost import Pool

from ranking.data import (
    search_starts,
    validate_target,
)
from ranking.ensemble import (
    PREDICT_TREES,
    QUERY_MODELS,
    fit_query_model,
)
from ranking.features import CATEGORICAL_FEATURES
from ranking.hybrid.source import days
from ranking.hybrid.network import (
    design,
    train,
)

BASE = "base rel hist tfidf bm25"
COMMON = BASE + " age competition textrel personal numbers words length"
CONTEXT = COMMON + " pricing intent"
SEEDS = (42, 17, 103)


def read_block(name):

    return duckdb.execute(f"SELECT * FROM 'features/{name}.parquet'").df()


def split(stage):

    labels = read_block("labels")
    cutoff = min(days(stage)[1])
    valid = labels.day.to_numpy() >= cutoff
    at = int(valid.argmax())
    assert at > 0 and valid[at:].all()
    train = labels.iloc[:at]
    holdout = labels.iloc[at:]
    assert train.day.max() + 1 < holdout.day.min()
    validate_target(train.target)
    if stage == "pack":
        assert holdout.target.isna().all()
    else:
        validate_target(holdout.target)

    starts = search_starts(train)
    target = train.target.to_numpy(dtype=np.int64)
    sizes = np.diff(starts, append=at)

    varying = np.minimum.reduceat(target, starts) != np.maximum.reduceat(
        target, starts
    )

    if not varying.any():
        raise ValueError("No searches with different targets")

    rows = np.flatnonzero(np.repeat(varying, sizes))
    validation = search_starts(holdout)

    return {
        "total": len(labels),
        "rows": np.r_[rows, at : len(labels)],
        "target": target[rows],
        "sizes": sizes[varying],
        "keys": np.flatnonzero(varying),
        "valid_starts": validation,
        "valid_sizes": np.diff(validation, append=len(holdout)),
    }


def inputs(
        blocks,
        ctx
):

    tables = []

    for name in blocks.split():
        table = read_block(name)
        assert len(table) == ctx["total"]
        tables.append(table.iloc[ctx["rows"]].reset_index(drop=True))

    frame = pd.concat(tables, axis=1)
    assert frame.columns.is_unique
    assert not set(frame.columns) & {"day", "target", "search_id", "item_id"}

    return frame


def tree_scores(
        ctx,
        blocks,
        configurations,
        limit
):

    frame = inputs(blocks, ctx)
    n = len(ctx["target"])
    cats = list(CATEGORICAL_FEATURES)

    for key in cats:
        frame[key] = (
            frame[key].astype("Int64").astype("string").fillna("__missing__")
        )

    pool = Pool(
        frame.iloc[:n],
        label=ctx["target"],
        group_id=np.repeat(ctx["keys"], ctx["sizes"]),
        cat_features=cats,
        thread_count=4,
    )

    scores = []

    for seed, iterations in configurations:
        model = fit_query_model(
            pool,
            seed,
            iterations,
        )

        scores.append(
            model.predict(
                frame.iloc[n:],
                ntree_end=limit,
                thread_count=4,
            )
        )

        print(
            "QueryRMSE",
            seed,
            iterations,
            flush=True,
        )

    return np.stack(scores, axis=1)


def network_scores(
        ctx,
        blocks,
        seeds,
        *,
        fuzzy=False
):

    frame = inputs(blocks, ctx).astype(np.float32)
    n = len(ctx["target"])
    matrices = design(frame.iloc[:n], frame.iloc[n:])
    del frame
    scores = []

    for seed in seeds:
        scores.append(
            train(
                seed,
                matrices,
                ctx,
                fuzzy=fuzzy,
            )
        )

        print(
            "MLP",
            seed,
            len(matrices[2]),
            flush=True,
        )

    return np.stack(scores, axis=1).astype(float).mean(axis=1)


def normalize(
        vals,
        starts,
        sizes
):

    mean = (
        np.add.reduceat(
            vals,
            starts,
            axis=0,
        )
        / sizes[:, None]
    )

    centered = vals - np.repeat(
        mean,
        sizes,
        axis=0,
    )

    sigma = np.sqrt(
        np.add.reduceat(
            centered**2,
            starts,
            axis=0,
        )
        / sizes[:, None]
    )

    return centered / np.repeat(
        np.maximum(sigma, 1e-8),
        sizes,
        axis=0,
    )


def plain(
        ctx,
        *,
        save_components=False
):

    first = network_scores(
        ctx,
        CONTEXT,
        SEEDS,
    )

    second = network_scores(
        ctx,
        COMMON + " fuzzy",
        (*SEEDS, 7, 2026),
        fuzzy=True,
    )

    neural = (first + second) * 0.5

    trees = tree_scores(
        ctx,
        BASE,
        QUERY_MODELS,
        PREDICT_TREES,
    )

    if save_components:
        np.save("plain_neural.npy", neural)
        np.save("base_trees.npy", trees)

    values = np.column_stack([neural, neural, trees.mean(axis=1)])

    return normalize(
        values,
        ctx["valid_starts"],
        ctx["valid_sizes"],
    ).mean(axis=1)
