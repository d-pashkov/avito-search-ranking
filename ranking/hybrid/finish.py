import base64
import hashlib
import json
import sys
import zlib
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ranking.data import (
    PAIR_KEYS,
    load_table,
    validate_pairs,
)
from ranking.hybrid.source import days
from ranking.metrics import (
    ndcg_at_10,
    prepare_ndcg,
)
from ranking.submission import (
    prepare_submission,
    write_submission,
)


def digest(path):

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):

    return pd.read_csv(
        path,
        dtype=dict.fromkeys(PAIR_KEYS, "string"),
        keep_default_na=False,
        float_precision="round_trip",
    )


def independent(
        frame,
        score
):

    table = frame.assign(score=score)

    def dcg(key):

        ranked = table.sort_values(
            ["search_id", key, "item_id"], ascending=[True, False, True]
        )

        first = ranked.groupby("search_id", sort=False).head(10)
        rank = first.groupby("search_id", sort=False).cumcount().to_numpy() + 1
        values = first.target.to_numpy() / np.log2(1 + rank)

        return (
            pd.Series(values)
            .groupby(first.search_id.to_numpy(), sort=False)
            .sum()
        )

    best = dcg("target")

    actual = dcg("score")
    if not isinstance(best, pd.Series) or not isinstance(actual, pd.Series):
        raise ValueError("Expected one gain per search")

    active = best.gt(0)

    return actual.loc[active].div(best.loc[active])


def validate_packed(
        frame,
        packed
):

    lines = packed.read_text().splitlines()
    assert len(lines) == 3 and lines[0] == "BOOTCAMP-TOP10-1"
    table = frame.sort_values(PAIR_KEYS).reset_index(drop=True)
    fingerprint = hashlib.sha256()

    for q, i in table[PAIR_KEYS].itertuples(index=False, name=None):
        fingerprint.update(f"{len(q)}:{q}{len(i)}:{i}".encode())

    assert fingerprint.hexdigest() == lines[1]
    ids = table.search_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    counts = np.diff(starts, append=len(ids))

    dtype = (
        "u1"
        if max(counts) <= 256
        else ("<u2" if max(counts) <= 65536 else "<u4")
    )

    actual = np.frombuffer(
        zlib.decompress(base64.b64decode(lines[2], validate=True)), dtype=dtype
    )

    values = table.score.to_numpy()

    expected = np.concatenate(
        [
            np.argsort(-values[i : i + n], kind="stable")[:10]
            for i, n in zip(
                starts,
                counts,
                strict=True,
            )
        ]
    )

    np.testing.assert_array_equal(actual, expected)

    return len(starts), len(actual)


def forecast(
        data,
        frame,
        output
):

    with duckdb.connect(config={"threads": 2}) as db:
        load_table(
            db,
            data / "test.csv.gz",
            "test",
        )

        keys = db.sql("SELECT search_id,item_id FROM test").df()

    aligned = prepare_submission(
        keys,
        frame,
        read_csv(data / "sample_submission.csv"),
    )

    files = write_submission(
        aligned,
        data / "test.csv.gz",
        data / "pack_submission.py",
        output,
    )

    reread = read_csv(files.csv_path)

    for k in PAIR_KEYS:
        np.testing.assert_array_equal(
            aligned[k].to_numpy(), reread[k].to_numpy()
        )

    np.testing.assert_array_equal(
        reread.score.to_numpy(), aligned.score.to_numpy()
    )

    groups, placed = validate_packed(reread, files.packed_path)

    return {
        "searches": groups,
        "placed": placed,
        "files": {p.name: digest(p) for p in files},
    }


def finish(
        data,
        stage,
        output,
        ref,
        folder
):

    output.mkdir(parents=True, exist_ok=False)
    threshold = min(days(stage)[1])

    valid = duckdb.execute(f"""
        SELECT search_id,item_id,target FROM 'split.parquet' WHERE day>={threshold}
        ORDER BY search_id,item_id
    """).df()

    validate_pairs(valid)
    scores = np.load(folder / (ref + ".npy"))
    assert np.isfinite(scores).all() and len(scores) == len(valid)
    frame = valid[PAIR_KEYS].assign(score=scores)

    result = {
        "model": ref,
        "stage": stage,
        "rows": len(scores),
    }

    if stage == "pack":
        assert valid.target.isna().all()

        result.update(
            forecast(
                data,
                frame,
                output,
            )
        )
    else:
        metric = ndcg_at_10(prepare_ndcg(valid), scores)
        exact = independent(valid, scores)
        assert metric.by_search.search_id.tolist() == exact.index.tolist()

        np.testing.assert_allclose(
            metric.by_search.ndcg,
            exact,
            atol=1e-12,
            rtol=0,
        )

        metric.by_search.to_csv(output / "by_search.csv", index=False)
        frame.to_csv(output / "predictions.csv", index=False)

        result.update(
            ndcg=metric.mean,
            active=len(exact),
            zeros=int((exact == 0).sum()),
        )

    (output / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    finish(
        Path(sys.argv[1]),
        sys.argv[2],
        Path("result"),
        sys.argv[3],
        Path("."),
    )
