import subprocess

import numpy as np
import pandas as pd
import pytest

from ranking.data import PAIR_KEYS
from ranking.submission import (
    prepare_submission,
    write_submission,
)


@pytest.fixture
def keys():

    return pd.DataFrame(
        {
            "search_id": ["A", "A", "B", "B"],
            "item_id": ["2", "10", "2", "7"],
        }
    )


def test_scores_follow_test_or_template(keys):

    expected = keys.assign(score=[0.4, 0.7, 0.0, 0.3])
    predictions = expected.iloc[[3, 1, 0, 2]][["score", *PAIR_KEYS]]
    template = keys.iloc[::-1].assign(score=0.0)
    inputs = [keys, predictions, template]
    copies = [frame.copy() for frame in inputs]

    result = prepare_submission(keys, predictions)

    ordered = prepare_submission(
        keys,
        predictions,
        template,
    )

    pd.testing.assert_frame_equal(result, expected)

    pd.testing.assert_frame_equal(
        ordered, expected.iloc[::-1].reset_index(drop=True)
    )

    for frame, original in zip(
        inputs,
        copies,
        strict=True,
    ):
        pd.testing.assert_frame_equal(frame, original)


def test_all_candidates_and_integer_scores():

    keys = pd.DataFrame(
        {
            "search_id": ["A"] * 12,
            "item_id": [str(i) for i in range(12)],
        }
    )

    predictions = keys.assign(score=range(-6, 6))

    result = prepare_submission(
        keys,
        predictions,
        keys.assign(score=0),
    )

    pd.testing.assert_frame_equal(
        result, predictions.astype({"score": "float64"})
    )


def test_missing_pair_in_both_tables(keys):

    incomplete = keys.iloc[:-1].assign(score=0)

    with pytest.raises(ValueError, match="missing=1, extra=0"):
        prepare_submission(
            keys,
            incomplete,
            incomplete,
        )


def test_invalid_pairs(keys):

    predictions = keys.assign(score=1)

    with pytest.raises(ValueError, match="Duplicate pair"):
        prepare_submission(keys, predictions.iloc[[0, 0, 2, 3]])

    with pytest.raises(ValueError, match="missing=1, extra=0"):
        prepare_submission(keys, predictions.iloc[:-1])


def test_submission_columns(keys):

    predictions = keys.assign(score=0)
    duplicate = predictions[[*PAIR_KEYS, "score", "score"]]

    for invalid in [keys, predictions.assign(day=3), duplicate]:
        with pytest.raises(ValueError, match="predictions"):
            prepare_submission(keys, invalid)

        with pytest.raises(ValueError, match="template"):
            prepare_submission(
                keys,
                predictions,
                invalid,
            )


@pytest.mark.parametrize(
    "score",
    [
        "0.3",
        True,
        1j,
        np.nan,
        np.inf,
        -np.inf,
        pd.Series([1, 2, 3, None], dtype="Int64"),
    ],
)
def test_invalid_scores(
        keys,
        score
):

    with pytest.raises(ValueError, match="score"):
        prepare_submission(keys, keys.assign(score=score))


def test_write_and_protect_files(tmp_path):

    keys = pd.DataFrame(
        {
            "search_id": ["NA", "NA"],
            "item_id": ["002", "2"],
        }
    )

    answer = keys.assign(score=[0.5, 0.5000000000000001])
    candidates = tmp_path / "actual test.csv"
    keys.to_csv(candidates, index=False)
    packer = tmp_path / "test packer.py"

    packer.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "csv, flag, test, output, packed = sys.argv[1:]\n"
        "assert (flag, output) == ('--candidates', '--output')\n"
        "assert Path(test).name == 'actual test.csv'\n"
        "with open(packed, 'x') as file:\n"
        "    file.write(Path(csv).read_text())\n"
    )

    paths = write_submission(
        answer,
        candidates,
        packer,
        tmp_path,
    )

    csv, packed = paths
    assert paths.csv_path == csv
    assert paths.packed_path == packed
    assert csv == tmp_path / "submission.csv"
    assert packed == tmp_path / "submission-top10.txt"
    assert (
        csv.read_text()
        == "search_id,item_id,score\nNA,002,0.5\nNA,2,0.5000000000000001\n"
    )
    assert packed.read_bytes() == csv.read_bytes()

    other = answer.iloc[::-1]

    with pytest.raises(FileExistsError):
        write_submission(
            other,
            candidates,
            packer,
            tmp_path,
        )

    assert csv.read_bytes() == packed.read_bytes()
    csv.unlink()

    with pytest.raises(subprocess.CalledProcessError):
        write_submission(
            other,
            candidates,
            packer,
            tmp_path,
        )

    assert csv.read_text() == other.to_csv(index=False)
    assert packed.read_text() == answer.to_csv(index=False)
