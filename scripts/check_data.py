from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from ranking.data import (
    SEARCH_DAY_SQL,
    VALID_TARGETS,
    align_pairs,
    load_table,
)
from ranking.metrics import (
    load_evaluation_day,
    ndcg_at_10,
)


FILES = {
    "train": "train.csv.gz",
    "test": "test.csv.gz",
    "template": "sample_submission.csv",
}


def check_schema(
        db: duckdb.DuckDBPyConnection
) -> pd.DataFrame:

    schema = {}
    numeric = {"BIGINT", "DOUBLE", "INTEGER", "FLOAT"}

    for name in FILES:
        types = {
            row[0]: row[1]
            for row in db.sql(f"DESCRIBE {name}").fetchall()
        }

        schema[name] = types

        for key in ("search_id", "item_id"):
            if types.get(key) != "VARCHAR":
                raise ValueError(f"{name}.{key} must be VARCHAR")

        required = ["score"] if name == "template" else ["day", "pctr"]
        if name == "train":
            required.append("target")

        for column in required:
            if types.get(column) not in numeric:
                raise ValueError(f"Expected a numeric column {name}.{column}")

    features = set(schema["train"]) - {"target"}
    different = features ^ set(schema["test"])
    if different:
        raise ValueError(f"Different columns in train and test: {different}")

    for column in ("title", "query"):
        if column not in features:
            raise ValueError(f"Missing column {column}")

    return pd.DataFrame(schema).fillna("-")


def search_summary(
        db: duckdb.DuckDBPyConnection,
        name: str
) -> pd.DataFrame:

    actions = ""
    if name == "train":
        invalid = db.execute(
            """
            SELECT search_id, item_id, target FROM train
            WHERE target IS NULL OR target NOT IN ?
            LIMIT 1
            """,
            [VALID_TARGETS],
        ).fetchone()

        if invalid:
            search_id, item_id, target = invalid
            raise ValueError(
                f"Invalid target={target!r} for {search_id!r}/{item_id!r}"
            )

        actions = """
            count(*) FILTER (WHERE target = 1) AS opens,
            count(*) FILTER (WHERE target = 3) AS contacts,
            (max(target) > 0)::INT AS active_searches,
        """

    searches = db.sql(f"""
        SELECT search_id,
               {SEARCH_DAY_SQL} AS day,
               count(*) AS impressions, 1 AS searches,
               {actions}
               count(*) - count(nullif(query::VARCHAR, '')) AS missing_query,
               count(*) - count(nullif(title::VARCHAR, '')) AS missing_title
        FROM {name}
        GROUP BY search_id
    """).df()

    missing_day = searches["day"].isna()
    if missing_day.any():
        search_id = searches.loc[missing_day, "search_id"].iat[0]
        raise ValueError(f"Invalid day in {name} for search_id={search_id!r}")

    return searches.set_index("search_id")


def pctr_summary(
        db: duckdb.DuckDBPyConnection,
        train: pd.DataFrame
) -> pd.DataFrame:

    rows = []
    total = 0.0
    count = 0

    if train.empty:
        raise ValueError("No training days to evaluate")

    for day in train.index:
        frame, prepared = load_evaluation_day(db, day)
        scores = frame["pctr"].to_numpy(dtype=np.float64)
        by_search, mean = ndcg_at_10(prepared, scores)

        if len(by_search) != train.at[day, "active_searches"]:
            raise ValueError(f"Unexpected number of searches for day {day}")

        rows.append((day, len(by_search), mean))
        total += by_search["ndcg"].sum()
        count += len(by_search)

    rows.append(("all", count, total / count if count else None))

    return pd.DataFrame(
        rows,
        columns=["day", "active_searches", "ndcg_at_10"],
    ).set_index("day")


def check_data(
        directory: Path
) -> dict[str, pd.DataFrame]:

    with duckdb.connect() as db:
        start = perf_counter()

        for name, filename in FILES.items():
            load_table(
                db,
                directory / filename,
                name,
            )

        load_seconds = perf_counter() - start

        schema = check_schema(db)
        reference = db.sql("SELECT search_id, item_id FROM test").df()

        candidate = db.sql(
            "SELECT search_id, item_id, score FROM template"
        ).df()

        start = perf_counter()

        aligned = align_pairs(reference, candidate)

        align_seconds = perf_counter() - start
        keys = aligned.loc[:, reference.columns].reset_index(drop=True)
        if not keys.equals(reference.reset_index(drop=True)):
            raise ValueError("Aligned keys are out of test order")

        tables = {}
        sizes = {}

        for name in ("train", "test"):
            searches = search_summary(db, name)

            daily = cast(pd.DataFrame, searches.groupby("day").sum())
            tables[name] = daily
            sizes[name] = searches["impressions"].agg(["min", "median", "max"])

        tables["totals"] = pd.DataFrame(
            {
                "train": tables["train"].sum(),
                "test": tables["test"].sum(),
            }
        ).astype("Int64")

        tables["sizes"] = pd.DataFrame(sizes)
        tables["schema"] = schema
        tables["pctr"] = pctr_summary(db, tables["train"])

        tables["run"] = pd.DataFrame(
            {
                "pairs": [len(aligned)],
                "load_seconds": [load_seconds],
                "align_seconds": [align_seconds],
            }
        )

        return tables


def main() -> None:

    tables = check_data(Path("data"))
    folder = Path("runs") / f"check-data-{datetime.now():%Y%m%d-%H%M%S-%f}"
    folder.mkdir(parents=True)
    path = folder / "summary.txt"

    sections = []

    for name, table in tables.items():
        report = table.to_string(formatters={"ndcg_at_10": "{:.8f}".format})
        sections.append(f"{name}\n{report}")

    text = "\n\n".join(sections)
    path.write_text(text + "\n", encoding="utf-8")

    print(text)
    print(path)


if __name__ == "__main__":
    main()
