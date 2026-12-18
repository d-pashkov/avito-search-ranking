import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from ranking.data import (
    PAIR_KEYS,
    align_pairs,
)


class SubmissionPaths(NamedTuple):
    csv_path: Path
    packed_path: Path


def prepare_submission(
        test_keys: pd.DataFrame,
        predictions: pd.DataFrame,
        template: pd.DataFrame | None = None
) -> pd.DataFrame:

    expected = {*PAIR_KEYS, "score"}

    tables = {"predictions": predictions}

    if template is not None:
        tables["template"] = template

    for name, frame in tables.items():
        if (
            len(frame.columns) != len(expected) or
            set(frame.columns) != expected
        ):
            raise ValueError(
                f"{name} must contain exactly search_id, item_id, score"
            )

    reference = test_keys

    if template is not None:
        if not test_keys.equals(template[PAIR_KEYS]):
            align_pairs(test_keys, template)

        reference = template

    submission = align_pairs(reference, predictions)
    score = submission["score"]

    if not (
        pd.api.types.is_integer_dtype(score.dtype)
        or pd.api.types.is_float_dtype(score.dtype)
    ):
        raise ValueError("Expected integer or floating-point score")

    values = score.to_numpy(dtype=np.float64, na_value=np.nan)

    if not np.isfinite(values).all():
        raise ValueError("Every score must be finite")

    submission["score"] = values

    return submission


def write_submission(
        submission: pd.DataFrame,
        test_path: Path,
        packer_path: Path,
        output_dir: Path
) -> SubmissionPaths:

    csv_path = output_dir / "submission.csv"
    packed_path = output_dir / "submission-top10.txt"

    submission.to_csv(
        csv_path,
        index=False,
        mode="x",
    )

    command = [
        sys.executable,
        packer_path,
        csv_path,
        "--candidates",
        test_path,
        "--output",
        packed_path,
    ]

    subprocess.run(command, check=True)

    return SubmissionPaths(csv_path, packed_path)
