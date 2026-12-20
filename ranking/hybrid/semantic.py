import os
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd

from ranking.hybrid.blocks import save


def vocabulary(column):

    texts = pd.Index(sorted(set(column) - {""}, key=lambda x: (len(x), x)))
    ids = texts.get_indexer(column)
    assert np.array_equal(ids < 0, np.asarray(column == ""))

    return texts, ids


def source():

    return duckdb.execute("""
        SELECT search_id,pctr,user_item_views_7d,
            trim(replace(coalesce(query,''), '[скрыто]', ' ')) AS q,
            trim(replace(coalesce(title,''), '[скрыто]', ' ')) AS t
        FROM 'split.parquet'
    """).df()


def encode():

    import torch
    from transformers import (
        AutoModel,
        AutoTokenizer,
    )

    torch.set_num_threads(2)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    folder = Path("models/e5")

    tokenizer = AutoTokenizer.from_pretrained(
        folder,
        local_files_only=True,
        trust_remote_code=False,
    )

    model = AutoModel.from_pretrained(
        folder,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
    ).eval()

    if device == "mps":
        model.half()

    model.to(device)
    data = source()
    begin = perf_counter()

    for key, prefix in [("q", "query: "), ("t", "passage: ")]:
        path = Path("semantic") / key
        path.mkdir(exist_ok=True, parents=True)
        words, ids = vocabulary(data[key])
        np.save(path / "map.npy", ids.astype(np.int32))

        print(
            device,
            key,
            len(words),
            len(ids),
        )

        with torch.inference_mode():
            for begin_at in range(0, len(words), 16384):
                stop = min(begin_at + 16384, len(words))
                target = path / f"vectors{begin_at}.npy"

                vectors = np.empty(
                    (stop - begin_at, model.config.hidden_size),
                    dtype=np.float16,
                )

                for k in range(begin_at, stop, 384):
                    end = min(k + 384, stop)
                    texts = [prefix + s for s in words[k:end]]

                    inputs = tokenizer(
                        texts,
                        padding=True,
                        truncation=True,
                        max_length=128,
                        pad_to_multiple_of=8,
                        return_tensors="pt",
                    ).to(device)

                    hidden = model(**inputs).last_hidden_state.float()
                    mask = inputs.attention_mask[:, :, None].float()
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)

                    out = (
                        torch.nn.functional.normalize(pooled, dim=1)
                        .cpu()
                        .numpy()
                    )

                    assert np.isfinite(out).all()
                    vectors[k - begin_at : end - begin_at] = out

                np.save(path / "tmp.npy", vectors)
                os.replace(path / "tmp.npy", target)

                print(
                    key,
                    stop,
                    len(words),
                    round(perf_counter() - begin, 2),
                )


def matrix(name):

    folder = Path("semantic") / name
    ids = np.load(folder / "map.npy")

    parts = [
        np.load(folder / f"vectors{k}.npy", mmap_mode="r")
        for k in range(0, int(ids.max()) + 1, 16384)
    ]

    if not parts:
        raise ValueError(f"No nonempty texts in {name}")

    values = np.concatenate(
        parts + [np.zeros((1, parts[0].shape[1]), dtype=np.float16)]
    )

    assert len(values) == ids.max() + 2

    return values, ids


def affinity(
        z,
        weights,
        starts,
        sizes
):

    totals = np.add.reduceat(
        z * weights[:, None],
        starts,
        axis=0,
    )

    other = (
        np.repeat(
            totals,
            sizes,
            axis=0,
        )
        - z * weights[:, None]
    )

    denom = np.linalg.norm(other, axis=1)

    result = np.einsum(
        "ij,ij->i",
        z,
        other,
    ) / np.maximum(denom, 1e-6)

    result[denom < 1e-5] = 0

    return result


def features():

    raw = source()
    q, qi = matrix("q")
    t, ti = matrix("t")
    assert len(qi) == len(ti) == len(raw)
    assert np.array_equal(qi < 0, raw.q == "")
    assert np.array_equal(ti < 0, raw.t == "")
    groups = raw.search_id.to_numpy()
    start = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
    result = np.empty((len(qi), 4), dtype=np.float32)

    weights = [
        np.ones(len(groups), dtype=np.float32),
        raw.pctr.to_numpy().astype(np.float32),
        (raw.user_item_views_7d.fillna(0) > 0).to_numpy().astype(np.float32),
    ]

    for begin in range(0, len(start), 384):
        starts = start[begin : begin + 384]
        stop = start[begin + 384] if begin + 384 < len(start) else len(groups)
        part = slice(starts[0], stop)
        titles = t[ti[part]].astype(np.float32)
        texts = q[qi[part]].astype(np.float32)

        result[part, 0] = np.einsum(
            "ij,ij->i",
            titles,
            texts,
        )

        for k, w in enumerate(weights):
            result[part, k + 1] = affinity(
                titles,
                w[part],
                starts - starts[0],
                np.diff(starts, append=stop),
            )

    assert np.isfinite(result).all() and np.abs(result).max() < 1.002
    cos = pd.Series(result[:, 0])
    cos[(qi < 0) | (ti < 0)] = np.nan
    by = cos.groupby(groups, sort=False)
    save("e5", pd.DataFrame({"e5_score": cos}))

    save(
        "semrel",
        pd.DataFrame(
            {
                "e5_rank": by.rank(pct=True),
                "e5_diff": cos - by.transform("mean"),
                "e5_max": by.transform("max") - cos,
                "e5_std": (cos - by.transform("mean"))
                / (by.transform("std").fillna(0).to_numpy() + 1e-6),
            }
        ).astype(np.float32),
    )

    save(
        "consensus",
        pd.DataFrame(
            result[:, 1:],
            columns=["title_average", "title_popular", "title_previous"],
        ),
    )


if __name__ == "__main__":
    encode()
    features()
