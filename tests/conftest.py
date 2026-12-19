import json

import pandas as pd
import pytest

from scripts import run_experiment


@pytest.fixture
def run_report(
        tmp_path,
        monkeypatch
):

    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()

    def run(
            db,
            variant
    ):

        db.sql("SELECT * FROM train").df().to_csv(
            data / "train.csv.gz", index=False
        )

        run_experiment.main(variant)

        [folder] = (tmp_path / "runs").glob(f"{variant}-*")

        summary = json.loads(
            (folder / "summary.json").read_text(encoding="utf-8")
        )

        history = pd.read_csv(folder / "history.csv").set_index("trees")
        scores = pd.read_csv(folder / "by_search.csv")

        return summary, history, scores

    return run
