import sys
from pathlib import Path
from time import perf_counter

import duckdb
import pandas as pd

from ranking.data import (
    available_train_days,
    load_table,
)
from ranking.experiment import make_split
from ranking.features import (
    HISTORY_FEATURES,
    BASE_FEATURES,
)
from ranking.text import (
    fit_text,
    tfidf_scores,
    bm25_scores,
)
from ranking.hybrid.blocks import save


def days(stage):

    if stage == "pack":
        return list(range(5)), list(range(8, 13))

    if stage == "early":
        return [0], [2]

    split = make_split(stage)

    return list(split.train_days), [split.validation_day]


def prepare(
        data,
        stage
):

    begin = perf_counter()
    train, valid_days = days(stage)
    train_days = len(train)
    final = stage == "pack"
    if Path("split.parquet").exists():
        raise FileExistsError("Use a new folder for each run")

    Path("features").mkdir()

    with duckdb.connect(
        config={
            "threads": 3,
            "memory_limit": "2800MB",
        }
    ) as db:
        load_table(
            db,
            data / "train.csv.gz",
            "train",
        )

        if not set(train).issubset(available_train_days(db)):
            raise ValueError("Missing training days")

        test = "train"
        if final:
            load_table(
                db,
                data / "test.csv.gz",
                "candidates",
            )

            test = "candidates"

        labels = "NULL::BIGINT AS target" if final else "target"

        columns = ", ".join(
            [
                "search_id",
                "item_id",
                "day",
                *BASE_FEATURES,
                "query",
                "title",
                *HISTORY_FEATURES,
            ]
        )

        db.execute(
            f"""
            COPY (
                SELECT * FROM (
                    SELECT {columns},target FROM train WHERE day IN ?
                    UNION ALL BY NAME
                    SELECT {columns},{labels} FROM {test} WHERE day IN ?
                ) ORDER BY day < {train_days} DESC, search_id, item_id
            ) TO 'split.parquet' (FORMAT PARQUET)
        """,
            [train, valid_days],
        )

        db.execute("CREATE VIEW shown AS SELECT * FROM 'split.parquet'")

        info = db.sql("""
            SELECT count(*), count(DISTINCT (search_id,item_id)),
                count_if(search_id IS NULL OR item_id IS NULL OR search_id='' OR item_id=''),
                count(DISTINCT search_id),count(DISTINCT (search_id,day)),
                count_if(day<5 AND (target IS NULL OR target NOT IN (0,1,3))),
                count_if(day>=8 AND target IS NOT NULL),
                count_if(day IS NULL), list(DISTINCT day)
            FROM shown
        """).fetchall()[0]

        assert info[0] == info[1] and info[2] == 0 and info[3] == info[4]
        assert info[5:8] == (0, 0, 0)
        assert sorted(info[-1]) == train + valid_days
        if final:
            assert (
                info[0]
                == db.sql(
                    "SELECT (SELECT count(*) FROM train)+(SELECT count(*) FROM candidates)"
                ).fetchall()[0][0]
            )

        db.execute(
            "COPY (SELECT day,search_id,item_id,target FROM shown) TO 'features/labels.parquet' (FORMAT PARQUET)"
        )

        db.execute(
            "COPY (SELECT pctr,price,item_age_days,category,location_id FROM shown) TO 'features/base.parquet' (FORMAT PARQUET)"
        )

        db.execute(
            "COPY (SELECT COLUMNS('^user_|^price_vs_user_') FROM shown) TO 'features/hist.parquet' (FORMAT PARQUET)"
        )

        print(
            stage,
            info[0],
            info[3],
            perf_counter() - begin,
        )


def make_text(stage):

    train, _ = days(stage)

    data = duckdb.execute(
        "SELECT item_id, day, query, title FROM 'split.parquet'"
    ).df()

    model = fit_text(data.loc[data.day.isin(train)])
    queries = data["query"].fillna("").to_numpy()
    titles = data["title"].fillna("").to_numpy()

    save(
        "tfidf",
        pd.DataFrame(
            {
                "tfidf": tfidf_scores(
                    queries,
                    titles,
                    model.encoder,
                )
            }
        ),
    )

    save(
        "bm25",
        pd.DataFrame(
            {
                "bm25": bm25_scores(
                    queries,
                    titles,
                    model,
                )
            }
        ),
    )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2])
    make_text(sys.argv[2])
