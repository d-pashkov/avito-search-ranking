import re
from collections import Counter
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from ranking.hybrid.fit import (
    BASE,
    inputs,
)


ALIASES = {
    "айфон": "iphone",
    "айфoн": "iphone",
    "самсунг": "samsung",
    "ксиаоми": "xiaomi",
    "сяоми": "xiaomi",
    "плейстейшен": "playstation",
    "плейстейшн": "playstation",
    "про": "pro",
    "макс": "max",
    "плюс": "plus",
    "мини": "mini",
    "гб": "gb",
    "тб": "tb",
    "вт": "w",
    "см": "cm",
    "мм": "mm",
    "ультра": "ultra",
    "сони": "sony",
    "пс": "ps",
    "ноут": "note",
    "галакси": "galaxy",
}

pattern = re.compile(r"[a-zа-я]+|[0-9]+")


@lru_cache(maxsize=16384)
def parsed(text):

    parts = pattern.findall(
        text.lower().replace("ё", "е").replace("[скрыто]", " ")
    )

    words = [
        ALIASES[x] if x in ALIASES else x
        for x in parts
    ]

    return (
        " ".join(words),
        frozenset(words),
        frozenset(
            x
            for x in words
            if x.isdigit()
        ),
        len(words),
    )


def lexical(
        query,
        title,
        sizes
):

    data = np.zeros((len(query), 10), dtype=np.float32)
    pos = 0

    for size in sizes:
        limit = pos + size

        items = [
            parsed(text)
            for text in title[pos:limit]
        ]

        freq = Counter(
            w
            for _, tokens, _, _ in items
            for w in tokens
        )

        for i, (text, words, nums, length) in enumerate(items, pos):
            q, terms, numbers, _ = parsed(query[i])
            shared = len(terms & words)
            extra = words - terms

            data[i] = (
                bool(numbers and numbers <= nums),
                bool(numbers and nums and numbers - nums),
                shared / max(len(terms), 1),
                shared / max(len(words), 1),
                bool(q and q == text),
                bool(q and q in text),
                length,
                len(title[i]),
                sum(freq[w] for w in words) / (size * max(len(words), 1)),
                sum(freq[w] for w in extra) / (size * max(len(extra), 1)),
            )

        pos = limit

    assert pos == len(query)

    return pd.DataFrame(
        data,
        columns=[
            "num_present",
            "num_conflict",
            "share_query",
            "share_title",
            "same_title",
            "contains_query",
            "n_tokens",
            "n_chars",
            "avg_token",
            "avg_extra",
        ],
    )


def comparisons(
        frame,
        titles,
        sizes
):

    key = np.repeat(np.arange(len(sizes)), sizes)
    price = np.log1p(frame.price)
    ctr = frame.pctr
    age = np.log1p(frame.item_age_days)
    budget = frame.price_vs_user_logcat_median_7d.abs()
    title = pd.factorize(titles)[0]

    def by(x):

        return x.groupby(key, sort=False)

    def z(x):

        return (x - by(x).transform("mean")) / by(x).transform("std").clip(
            lower=1e-8
        )

    def rank(x):

        return by(x).rank(pct=True)

    def count(
            *fields
    ):

        return ctr.groupby([key, *fields], sort=False).transform("size")

    tf = rank(frame.tfidf)

    out = {
        "slate_size": np.repeat(sizes, sizes),
        "z_ctr": z(ctr),
        "z_cost": z(price),
        "ctr_ratio": ctr / (by(ctr).transform("median") + 0.0001),
        "pct_word": tf,
        "pct_bm": rank(frame.bm25),
        "pct_days": rank(age),
        "abs_user": budget,
        "pct_user": rank(budget),
        "copies_cost": count(frame.price),
        "copies_name": count(title),
        "copies_pair": count(frame.price, title),
        "uneven": (frame.price % 100 != 0).astype(int)
        + (frame.price % 10 != 0).astype(int),
    }

    for name, mask in (
        ("text", tf >= 0.75),
        ("pctr", frame.pctr_position >= 0.75),
        ("view", frame.user_item_views_7d > 0),
    ):
        gap = price - by(price.where(mask)).transform("median")
        out[name + "_deviation"] = gap
        out[name + "_absolute"] = gap.abs()

    for source, field in (("name", title), ("cost", frame.price)):
        for name, feature in (("cost", price), ("ctr", ctr), ("age", age)):
            if name != source:
                out[source + "_" + name] = feature - feature.groupby(
                    [key, field], sort=False
                ).transform("median")

    minimum = by(budget).transform("min")
    out["budget_min"] = minimum
    out["budget_delta"] = budget - minimum

    return pd.DataFrame(out).astype("float32")


def features(ctx):

    sizes = np.r_[ctx["sizes"], ctx["valid_sizes"]]

    data = duckdb.execute(
        "SELECT coalesce(query,'') AS q, coalesce(title,'') AS t FROM 'split.parquet'"
    ).df()

    if len(data) != ctx["total"]:
        raise ValueError("Text rows do not match the split")

    selected = data.iloc[ctx["rows"]].reset_index(drop=True)
    del data
    table = inputs(BASE, ctx).drop(columns="location_id")
    title = selected.t.to_numpy()

    cols = comparisons(
        table,
        title,
        sizes,
    )

    lex = lexical(
        selected.q.to_numpy(),
        title,
        sizes,
    )

    return pd.concat(
        [table, cols.loc[:, :"uneven"], lex, cols.loc[:, "text_deviation":]],
        axis=1,
    ).astype("float32")
