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
