from time import perf_counter

import duckdb
import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from ranking.hybrid.blocks import save


def modern():

    path = "models/modern"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    model, report = AutoModelForSequenceClassification.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        output_loading_info=True,
        attn_implementation="eager",
    )

    assert not report["missing_keys"] and not report["mismatched_keys"]

    return tokenizer, model.eval()


def score(
        model,
        tokens,
        device
):

    supported = {
        k: v.to(device)
        for k, v in tokens.items()
        if k != "token_type_ids"
    }

    return model(**supported).logits.flatten().float().cpu()


def main():

    start = perf_counter()
    torch.set_num_threads(2)
    db = duckdb.connect(config={"threads": 2})

    db.execute("""
        CREATE TEMP TABLE inputs AS
        SELECT row_number() over () - 1 AS pos,
               trim(replace(coalesce(query,''), '[скрыто]', ' ')) AS q,
               trim(replace(coalesce(title,''), '[скрыто]', ' ')) AS t
        FROM 'split.parquet'
    """)

    db.execute("""
        CREATE TEMP TABLE pairs AS
        SELECT *, row_number() OVER (ORDER BY length(q)+length(t), q, t) - 1 AS idx
        FROM (SELECT DISTINCT q,t FROM inputs WHERE q <> '' AND t <> '')
    """)

    pairs = db.sql("SELECT q,t FROM pairs ORDER BY idx").df()

    print(
        "pairs",
        len(pairs),
        perf_counter() - start,
    )

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer, model = modern()
    if device == "mps":
        model.half()

    model.to(device)
    batch = 256
    chunk = batch * 128
    values = np.empty(len(pairs), dtype="float32")

    with torch.inference_mode():
        for start_row in range(0, len(pairs), chunk):
            stop = min(start_row + chunk, len(pairs))

            for offset in range(start_row, stop, batch):
                block = pairs.iloc[offset : offset + batch]

                tokens = tokenizer(
                    block.q.tolist(),
                    block.t.tolist(),
                    padding=True,
                    pad_to_multiple_of=8,
                    return_tensors="pt",
                )

                result = score(
                    model,
                    tokens,
                    device,
                ).numpy()

                assert np.isfinite(result).all()
                values[offset : offset + len(block)] = result

            print(
                stop,
                len(pairs),
                round(perf_counter() - start, 2),
                round(float(values[start_row:stop].mean()), 3),
            )

    del pairs

    index = (
        db.sql("""
        SELECT coalesce(idx,-1) AS i FROM inputs LEFT JOIN pairs USING(q,t) ORDER BY pos
    """)
        .df()
        .i.to_numpy()
    )

    mask = (
        db.sql("SELECT q='' OR t='' AS missing FROM inputs ORDER BY pos")
        .df()
        .missing.to_numpy()
    )

    np.testing.assert_array_equal(index < 0, mask)
    assert (np.unique(index[~mask]) == np.arange(len(values))).all()
    print("empty pairs", mask.sum())

    full = np.full(
        len(index),
        np.nan,
        dtype=np.float32,
    )

    full[~mask] = values[index[~mask]]
    save("cross", pd.DataFrame({"modern": full}))

    print(
        "finished",
        np.nanquantile(full, [0, 0.1, 0.5, 0.9, 1]),
        perf_counter() - start,
    )


if __name__ == "__main__":
    main()
