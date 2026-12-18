from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


PAIR_KEYS = ["search_id", "item_id"]
VALID_TARGETS = (0, 1, 3)

SEARCH_DAY_SQL = """
    CASE WHEN count(day) = count(*) AND min(day) = max(day)
         THEN min(day) END
"""


def _validate_pair_columns(frame):

    for column in PAIR_KEYS:
        if column not in frame.columns:
            raise ValueError(f"Missing required column '{column}'")

    if frame.empty:
        raise ValueError("DataFrame is empty")

    for column in PAIR_KEYS:
        series = frame[column]

        if not isinstance(series, pd.Series):
            raise ValueError(f"Ambiguous key column '{column}'")

        if not pd.api.types.is_string_dtype(series):
            raise ValueError(f"Expected string values in '{column}'")

        if series.isna().any() or series.eq("").any():
            raise ValueError(
                f"Column '{column}' contains missing or empty values"
            )


def validate_pairs(
        frame: pd.DataFrame
) -> None:

    _validate_pair_columns(frame)
    duplicates = frame.duplicated(subset=PAIR_KEYS)

    if duplicates.any():
        position = int(duplicates.argmax())
        search_id = frame["search_id"].iat[position]
        item_id = frame["item_id"].iat[position]

        raise ValueError(
            f"Duplicate pair: search_id='{search_id}', item_id='{item_id}'"
        )


def validate_target(target):

    if not target.isin(VALID_TARGETS).all():
        raise ValueError(f"Expected target values in {VALID_TARGETS}")


def align_pairs(
        reference: pd.DataFrame,
        candidate: pd.DataFrame
) -> pd.DataFrame:

    validate_pairs(reference)
    validate_pairs(candidate)

    if list(candidate.columns).count("score") != 1:
        raise ValueError("Expected exactly one 'score' column")

    reference_pairs = reference.loc[:, PAIR_KEYS]
    candidate_scores = candidate.loc[:, [*PAIR_KEYS, "score"]]

    merged_pairs = reference_pairs.merge(
        candidate_scores,
        indicator=True,
        sort=False,
        how="left",
        on=PAIR_KEYS,
    )

    missing_mask = merged_pairs["_merge"].eq("left_only")
    missing_counter = int(missing_mask.sum())
    matched_counter = len(reference) - missing_counter
    extra_counter = len(candidate) - matched_counter

    if not missing_counter and not extra_counter:
        return merged_pairs.loc[:, [*PAIR_KEYS, "score"]]

    message = (
        f"Pair mismatch: missing={missing_counter}, extra={extra_counter}"
    )

    if missing_counter:
        position = int(missing_mask.argmax())
        search_id = merged_pairs["search_id"].iat[position]
        item_id = merged_pairs["item_id"].iat[position]

        message += (
            f"\nMissing pair: search_id='{search_id}', item_id='{item_id}'"
        )

    if extra_counter:
        extra_pairs = reference_pairs.merge(
            candidate_scores.loc[:, PAIR_KEYS],
            how="right_anti",
            on=PAIR_KEYS,
        )

        search_id = extra_pairs["search_id"].iat[0]
        item_id = extra_pairs["item_id"].iat[0]

        message += (
            f"\nExtra pair: search_id='{search_id}', item_id='{item_id}'"
        )

    raise ValueError(message)


def load_table(
        connection: duckdb.DuckDBPyConnection,
        path: Path,
        name: str
) -> None:

    key_types = dict.fromkeys(PAIR_KEYS, "VARCHAR")

    table = connection.read_csv(
        str(path),
        header=True,
        dtype=key_types,
    )

    table.create(name)


def available_train_days(db):

    rows = db.execute(f"""
        SELECT DISTINCT {SEARCH_DAY_SQL} AS day
        FROM train
        GROUP BY search_id
    """).fetchall()

    days = {row[0] for row in rows}

    if None in days:
        raise ValueError("Expected one non-null day per search")

    return days


def load_labeled_days(
        db,
        days,
        *,
        feature_columns=None
):

    if feature_columns is None:
        feature_columns = ["pctr"]

    names = {
        column.lower()
        for column in feature_columns
    }

    if not names or len(names) != len(feature_columns):
        raise ValueError("Expected a non-empty set of unique feature columns")

    forbidden = names & {*PAIR_KEYS, "day", "target"}

    if forbidden:
        raise ValueError(f"Forbidden feature columns: {sorted(forbidden)}")

    frame = db.execute(
        """
        SELECT search_id, item_id, target, COLUMNS(?)
        FROM train
        WHERE day IN ?
        ORDER BY search_id, item_id
        """,
        [list(feature_columns), list(days)],
    ).df()

    _validate_pair_columns(frame)

    return frame


def validate_pair_order(frame):

    search_ids = frame["search_id"].to_numpy()
    item_ids = frame["item_id"].to_numpy()

    is_start = np.ones(len(frame), dtype=bool)
    is_start[1:] = search_ids[1:] != search_ids[:-1]

    group_ids = search_ids[is_start]

    if (group_ids[1:] <= group_ids[:-1]).any():
        raise ValueError("Expected rows ordered by search_id")

    invalid = (item_ids[1:] <= item_ids[:-1]) & ~is_start[1:]

    if invalid.any():
        position = invalid.argmax() + 1

        raise ValueError(
            "Expected unique, increasing item_id values for "
            f"search_id='{search_ids[position]}', got '{item_ids[position]}'"
        )

    return is_start


def search_starts(frame):

    if frame.empty:
        return np.empty(0, dtype=int)

    _validate_pair_columns(frame)
    is_start = validate_pair_order(frame)

    return np.flatnonzero(is_start)


def load_test_days(
        db,
        feature_columns
):

    days = db.execute(f"""
        SELECT DISTINCT {SEARCH_DAY_SQL} AS day
        FROM test
        GROUP BY search_id
    """).fetchall()

    if {row[0] for row in days} != set(range(8, 13)):
        raise ValueError("Expected one day per search and test days 8 to 12")

    for day in range(8, 13):
        frame = db.execute(
            """
            SELECT search_id, item_id, COLUMNS(?)
            FROM test
            WHERE day = ?
            ORDER BY search_id, item_id
            """,
            [list(feature_columns), day],
        ).df()

        _validate_pair_columns(frame)
        validate_pair_order(frame)
        yield day, frame
