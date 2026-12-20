import sys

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
BUYER_SEEDS = (*SEEDS, 7, 2026, 123, 1001, 128, 2027)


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


SEMANTIC = " e5 semrel consensus cross"
PROJECTION = " centered_e5 product_e5 projected_e5"


def calibrated(
        neural,
        trees,
        ctx
):

    values = np.column_stack([neural, neural, neural, trees])
    starts = ctx["valid_starts"]
    sizes = ctx["valid_sizes"]

    means = (
        np.add.reduceat(
            values,
            starts,
            axis=0,
        )
        / sizes[:, None]
    )

    values -= np.repeat(
        means,
        sizes,
        axis=0,
    )

    values[:, -1] *= 20

    return values.mean(axis=1)


def combine_branches(
        projection,
        direct
):

    if projection.shape != direct.shape:
        raise ValueError("Mismatched semantic predictions")

    return (projection + direct) * 0.5


def buyer_scores(
        ctx,
        projection,
        tree,
        seeds
):

    personal = network_scores(
        ctx,
        CONTEXT + SEMANTIC + " wallet reactions profiles",
        seeds,
    )

    direct = calibrated(
        personal,
        tree,
        ctx,
    )

    return combine_branches(projection=projection, direct=direct)


def semantic_scores(
        ctx,
        choice
):

    seeds = SEEDS[:1] if choice == "direct" else SEEDS

    trees = tree_scores(
        ctx,
        BASE + SEMANTIC,
        [(seed, 320) for seed in seeds],
        320,
    )

    results = {}
    if choice != "direct":
        projected = network_scores(
            ctx,
            CONTEXT + PROJECTION,
            SEEDS,
        )

        results["projection"] = calibrated(
            projected,
            trees.mean(axis=1),
            ctx,
        )

    if choice == "buyer9":
        results["semantic_tree"] = trees[:, 0]

    if choice in ("buyer", "buyer9"):
        results["buyer_semantic"] = buyer_scores(
            ctx,
            projection=results["projection"],
            tree=trees[:, 0],
            seeds=BUYER_SEEDS if choice == "buyer9" else SEEDS,
        )

        return results

    if choice != "projection":
        direct = network_scores(
            ctx,
            CONTEXT + SEMANTIC,
            SEEDS,
        )

        results["direct"] = calibrated(
            direct,
            trees[:, 0],
            ctx,
        )

    if len(results) == 2:
        results["both"] = combine_branches(
            results["projection"], results["direct"]
        )

    return results


def adjust_revisit(
        semantic,
        fallback,
        ctx,
        views
):

    starts = ctx["valid_starts"]
    sizes = ctx["valid_sizes"]
    if semantic.shape != fallback.shape or semantic.shape != views.shape:
        raise ValueError("Mismatched predictions and views")

    repeat = np.repeat(np.maximum.reduceat(views > 0, starts), sizes)

    current = normalize(
        semantic[:, None],
        starts,
        sizes,
    ).ravel()

    backup = normalize(
        fallback[:, None],
        starts,
        sizes,
    ).ravel()

    return np.where(
        repeat,
        (current + backup) * 0.5,
        current,
    )


def fit(
        stage,
        choice
):

    ctx = split(stage)
    if choice == "plain":
        results = {"plain": plain(ctx)}
    else:
        results = semantic_scores(ctx, choice)

    if choice in ("projected", "buyer", "buyer9"):
        semantic = results[
            "both" if choice == "projected" else "buyer_semantic"
        ]

        results["plain"] = plain(ctx, save_components=choice == "buyer9")
        views = read_block("hist")["user_item_views_7d"].fillna(0).to_numpy()

        results[choice] = adjust_revisit(
            semantic=semantic,
            fallback=results["plain"],
            ctx=ctx,
            views=views[-len(semantic) :],
        )

    for name, scores in results.items():
        if (
            scores.shape != (ctx["valid_sizes"].sum(),) or
            not np.isfinite(scores).all()
        ):
            raise ValueError(f"Invalid scores for {name}")

        np.save(name + ".npy", scores)


if __name__ == "__main__":
    fit(sys.argv[1], sys.argv[2])
