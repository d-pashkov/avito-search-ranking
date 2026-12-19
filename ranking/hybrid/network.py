import numpy as np
import torch
from torch import nn


def design(
        train,
        valid
):

    train = train.drop(columns=["category", "location_id"])
    valid = valid.drop(columns=["category", "location_id"])
    fields = train.columns.tolist()

    logged = {
        "price",
        "item_age_days",
        "user_views_7d",
        "user_item_views_7d",
        "user_logcat_views_7d",
        "user_item_hours_since_view",
        "user_logcat_hours_since_view",
        "user_logcat_median_view_price_7d",
        "bm25",
        "price_repeats",
        "title_repeats",
    }

    out = []
    names = []
    n = len(train)

    for name in fields:
        column = np.r_[
            train[name].to_numpy(dtype="float32", na_value=np.nan),
            valid[name].to_numpy(dtype="float32", na_value=np.nan),
        ]

        if name in logged:
            column = np.log1p(column)

        if name in ("price_gap", "price_vs_user_logcat_median_7d"):
            out.append(np.nan_to_num(np.abs(column), nan=0.0).clip(0, 4))
            names.append("absolute_" + name)

        if name == "pctr":
            out.append(np.log(column.clip(1e-4, 1.0)))
            names.append("log_pctr")

        if np.isnan(column[:n]).any():
            out.append(np.isnan(column).astype("float32"))
            names.append("missing_" + name)

        if name == "user_item_views_7d":
            out.append((column > 0).astype("float32"))
            names.append("previously_seen")

        column = np.nan_to_num(column, nan=0.0)
        out.append(column)
        names.append(name)

    matrix = np.ascontiguousarray(np.stack(out, axis=1))
    mean = matrix[:n].mean(axis=0, dtype=np.float64)
    sd = matrix[:n].std(axis=0, dtype=np.float64)
    matrix -= mean
    matrix /= np.maximum(0.1, sd)

    np.clip(
        matrix,
        -5,
        5,
        out=matrix,
    )

    assert np.isfinite(matrix).all()

    return torch.from_numpy(matrix[:n]), torch.from_numpy(matrix[n:]), names


def indexes(
        starts,
        sizes,
        batch
):

    counts = sizes[batch]
    offsets = np.r_[0, counts.cumsum()[:-1]]
    local = np.arange(counts.sum()) - np.repeat(offsets, counts)
    rows = np.repeat(starts[batch], counts) + local
    groups = np.repeat(np.arange(len(batch)), counts)

    return torch.from_numpy(rows), torch.from_numpy(groups)


def ideal_gain(
        labels,
        sizes
):

    begins = np.r_[0, sizes.cumsum()[:-1]]
    discounts = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 12)))]
    best = discounts[np.minimum(10, np.add.reduceat(labels > 0, begins))]
    best += 2 * discounts[np.minimum(10, np.add.reduceat(labels == 3, begins))]
    assert (best > 0).all()

    return np.repeat(best, sizes)


def totals(
        x,
        ids,
        n
):

    return x.new_zeros((n, *x.shape[1:])).index_add_(
        0,
        ids,
        x,
    )


def log_probs(
        score,
        ids,
        n
):

    maximum = score.detach().new_full((n,), -torch.inf)

    maximum.scatter_reduce_(
        0,
        ids,
        score.detach(),
        reduce="amax",
    )

    centered = score - maximum[ids]

    return (
        centered
        - totals(
            centered.exp(),
            ids,
            n,
        ).log()[ids]
    )


def train(
        seed,
        design_data,
        ctx,
        *,
        fuzzy=False
):

    x, v, _ = design_data
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    target = ctx["target"]
    sizes = ctx["sizes"]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    ideal = ideal_gain(target, sizes)
    if fuzzy:
        y = torch.as_tensor(target / ideal, dtype=torch.float32)
    else:
        y = torch.as_tensor(target, dtype=torch.float32) / torch.as_tensor(
            ideal, dtype=torch.float32
        )

    model = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.003,
        weight_decay=0.01,
    )

    for _ in range(4):
        order = rng.permutation(len(sizes))

        for first in range(0, len(order), 128):
            batch = order[first : first + 128]

            rows, groups = indexes(
                starts,
                sizes,
                batch,
            )

            values = model(x[rows]).flatten()
            if not fuzzy:
                loss = -(
                    y[rows]
                    * log_probs(
                        values,
                        groups,
                        len(batch),
                    )
                ).sum() / len(batch)
            else:
                mass = torch.zeros(len(batch)).index_add_(
                    0,
                    groups,
                    values.exp(),
                )

                loss = (y[rows] * (mass.log()[groups] - values)).sum() / len(
                    batch
                )

            if not torch.isfinite(loss):
                raise ValueError("Non-finite listwise loss")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    model.eval()

    with torch.inference_mode():
        if fuzzy:
            return torch.cat(
                [
                    model(piece).flatten()
                    for piece in v.split(16384)
                ]
            ).numpy()

        results = []
        at = 0
        counts = ctx["valid_sizes"]

        for first in range(0, len(counts), 384):
            stop = at + counts[first : first + 384].sum()
            results.append(model(v[at:stop]).flatten())
            at = stop

        assert at == len(v)

        return torch.cat(results).numpy()
