import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import (
    CatBoostRanker,
    Pool,
)

from ranking.hybrid.comparable import features
from ranking.hybrid.fit import (
    CONTEXT,
    SEEDS,
    SEMANTIC,
    adjust_revisit,
    inputs,
    normalize,
    split,
)
from ranking.hybrid.network import (
    design,
    train,
)


TREE_INPUTS = SEMANTIC + " wallet reactions profiles"
BUYER_INPUTS = CONTEXT + TREE_INPUTS


def extra_inputs(
        values,
        n
):

    x = values.to_numpy(
        dtype=np.float32,
        na_value=np.nan,
        copy=True,
    )

    missing = np.isnan(x)
    if missing.any():
        kept = missing[:n].any(axis=0)
        x[missing] = 0
        x = np.concatenate([x, missing[:, kept].astype(np.float32)], axis=1)

    assert np.isfinite(x).all()
    mean = x[:n].mean(axis=0, dtype=np.float64)
    sd = x[:n].std(axis=0, dtype=np.float64)
    x -= mean
    x /= np.maximum(0.05, sd)

    np.clip(
        x,
        -5,
        5,
        out=x,
    )

    return torch.from_numpy(np.ascontiguousarray(x))


def price_network(
        ctx,
        comparisons
):

    n = len(ctx["target"])
    data = inputs(BUYER_INPUTS, ctx).astype("float32")
    x, v, _ = design(data.iloc[:n], data.iloc[n:])
    del data
    z = extra_inputs(comparisons, n)
    matrices = (torch.cat([x, z[:n]], dim=1), torch.cat([v, z[n:]], dim=1), [])
    del x, v, z

    predictions = [
        train(
            seed,
            matrices,
            ctx,
        )
        for seed in SEEDS
    ]

    return np.mean(
        predictions,
        axis=0,
        dtype=np.float64,
    )


def boosted(
        ctx,
        table
):

    n = len(ctx["target"])
    richer = inputs(TREE_INPUTS, ctx).astype("float32")
    frame = pd.concat([table, richer], axis=1)

    training = Pool(
        frame.iloc[:n],
        label=ctx["target"],
        group_id=np.repeat(ctx["keys"], ctx["sizes"]),
        thread_count=8,
    )

    valid = Pool(frame.iloc[n:], thread_count=8)
    scores = []

    for seed in SEEDS:
        model = CatBoostRanker(
            iterations=280,
            depth=6,
            learning_rate=0.08,
            loss_function="QueryRMSE",
            random_seed=seed,
            allow_writing_files=False,
            thread_count=8,
            verbose=False,
        )

        model.fit(training)
        scores.append(model.predict(valid, thread_count=8))

    return np.mean(scores, axis=0)


def merge(
        ctx,
        tree,
        net,
        views,
        *,
        buyer9,
        plain,
        semantic_tree,
        projection,
        plain_neural,
        close
):

    starts = ctx["valid_starts"]
    sizes = ctx["valid_sizes"]

    for values in (
        tree,
        net,
        views,
        buyer9,
        plain,
        semantic_tree,
        projection,
        plain_neural,
        close,
    ):
        if values.shape != (sizes.sum(),) or not np.isfinite(values).all():
            raise ValueError("Invalid input to the price blend")

    def z(values):

        return normalize(
            values[:, None],
            starts,
            sizes,
        )[:, 0]

    def centered(values):

        return values - np.repeat(
            np.add.reduceat(values, starts) / sizes, sizes
        )

    branch = (3 * centered(net) + 20 * centered(semantic_tree)) / 4
    combined = 0.5 * (branch + projection)

    revised = adjust_revisit(
        semantic=combined,
        fallback=plain,
        ctx=ctx,
        views=views,
    )

    cost = (revised + buyer9) * 0.5

    reviewed = np.repeat(np.maximum.reduceat(views > 0, starts), sizes)
    weight = 1 / 3
    fallback = weight * z(plain_neural) + (1 - weight) * z(tree)

    price = cost + 0.5 * np.where(
        reviewed,
        z(fallback) - z(plain),
        0.0,
    )

    return price + (close - buyer9)


def apply(stage):

    ctx = split(stage)
    table = features(ctx)
    assert len(table) == len(ctx["rows"]) and table.shape[1] == 56
    views = table.user_item_views_7d.fillna(0).to_numpy()[len(ctx["target"]) :]
    extra = table.loc[:, "text_deviation":"budget_delta"].copy()
    assert extra.shape[1] == 13
    tree = boosted(ctx, table)
    del table
    gc.collect()
    net = price_network(ctx, extra)

    scores = merge(
        ctx,
        tree=tree,
        net=net,
        views=views,
        buyer9=np.load("buyer9.npy"),
        plain=np.load("plain.npy"),
        semantic_tree=np.load("semantic_tree.npy"),
        projection=np.load("projection.npy"),
        plain_neural=np.load("plain_neural.npy"),
        close=np.load("close.npy"),
    )

    assert (
        scores.shape == (ctx["valid_sizes"].sum(),)
        and np.isfinite(scores).all()
    )

    with Path("price_close.npy").open("xb") as file:
        np.save(file, scores)


if __name__ == "__main__":
    apply(sys.argv[1])
