import argparse
import hashlib
import json
import resource
import sys
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd

from ranking.data import (
    PAIR_KEYS,
    available_train_days,
    load_labeled_days,
    load_table,
    load_test_days,
    validate_pair_order,
    validate_target,
)
from ranking.ensemble import (
    PREDICT_TREES,
    fit_ensemble,
    predict_ensemble,
)
from ranking.experiment import load_split
from ranking.features import RANKING_COLUMNS
from ranking.metrics import ndcg_at_10
from ranking.submission import (
    prepare_submission,
    write_submission,
)


def evaluate(
        stage,
        data,
        folder
):

    started = perf_counter()

    with duckdb.connect(config={"threads": 4}) as db:
        load_table(
            db,
            data / "train.csv.gz",
            "train",
        )

        run = load_split(
            db,
            stage=stage,
            feature_columns=RANKING_COLUMNS,
        )

    loaded = perf_counter()

    print(
        "Training",
        run.split,
        flush=True,
    )

    text_model, models = fit_ensemble(
        run.train,
        run.train_target,
        run.train_starts,
    )

    trained = perf_counter()
    print("Evaluating", flush=True)

    scores = predict_ensemble(
        run.validation,
        text_model,
        models,
    )

    predicted = perf_counter()
    result = ndcg_at_10(run.evaluation, scores)
    baseline = ndcg_at_10(run.evaluation, run.validation["pctr"].to_numpy())
    if result.mean is None or baseline.mean is None:
        raise ValueError("No searches with actions to evaluate")

    by_search = baseline.by_search.rename(columns={"ndcg": "pctr"})
    if not by_search["search_id"].equals(result.by_search["search_id"]):
        raise ValueError("Expected identical search IDs in the same order")

    by_search["ensemble"] = result.by_search["ndcg"]
    by_search.to_csv(folder / "by_search.csv", index=False)
    predictions = run.validation[PAIR_KEYS].assign(score=scores)
    predictions.to_csv(folder / "predictions.csv", index=False)

    return models, {
        "days": run.split._asdict(),
        "load_seconds": loaded - started,
        "train_seconds": trained - loaded,
        "predict_seconds": predicted - trained,
        "evaluate_and_write_seconds": perf_counter() - predicted,
        "train_rows": len(run.train),
        "validation_rows": len(scores),
        "active_searches": len(by_search),
        "pctr": baseline.mean,
        "ensemble": result.mean,
        "delta": result.mean - baseline.mean,
    }


def make_submission(
        data,
        folder
):

    started = perf_counter()
    train_days = list(range(5))

    with duckdb.connect(config={"threads": 4}) as db:
        load_table(
            db,
            data / "train.csv.gz",
            "train",
        )

        if available_train_days(db) != set(train_days):
            raise ValueError("Expected train days 0 to 4")

        train = load_labeled_days(
            db,
            train_days,
            feature_columns=RANKING_COLUMNS,
        )

    target = train.pop("target")
    validate_target(target)
    starts = np.flatnonzero(validate_pair_order(train))
    train_rows = len(train)
    loaded = perf_counter()
    print("Training on days 0 to 4", flush=True)

    text_model, models = fit_ensemble(
        train,
        target,
        starts,
    )

    trained = perf_counter()
    del train, target, starts

    parts = []
    test_path = data / "test.csv.gz"

    with duckdb.connect(config={"threads": 4}) as db:
        load_table(
            db,
            test_path,
            "test",
        )

        keys = db.sql("SELECT search_id, item_id FROM test").df()

        for day, frame in load_test_days(db, RANKING_COLUMNS):
            print(f"Predicting day {day}", flush=True)

            scores = predict_ensemble(
                frame,
                text_model,
                models,
            )

            parts.append(frame[PAIR_KEYS].assign(score=scores))
            del frame, scores

    predicted = perf_counter()
    del text_model
    predictions = pd.concat(parts, ignore_index=True)
    del parts

    template = pd.read_csv(
        data / "sample_submission.csv",
        dtype=dict.fromkeys(PAIR_KEYS, "string"),
        keep_default_na=False,
    )

    submission = prepare_submission(
        keys,
        predictions,
        template,
    )

    del keys, predictions, template

    paths = write_submission(
        submission=submission,
        test_path=test_path,
        packer_path=data / "pack_submission.py",
        output_dir=folder,
    )

    return models, {
        "train_days": train_days,
        "load_seconds": loaded - started,
        "train_seconds": trained - loaded,
        "test_and_predict_seconds": predicted - trained,
        "pack_seconds": perf_counter() - predicted,
        "train_rows": train_rows,
        "test_rows": len(submission),
        "test_searches": submission["search_id"].nunique(),
        "outputs": {
            path.name: digest(path)
            for path in paths
        },
    }


def digest(path):

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(
        stage,
        data=Path("data")
):

    started = perf_counter()
    Path("runs").mkdir(exist_ok=True)
    folder = Path(mkdtemp(dir="runs", prefix=f"ranking-{stage}-"))
    print(folder, flush=True)
    inputs = ["train.csv.gz"]

    if stage == "pack":
        inputs.extend(
            ["test.csv.gz", "sample_submission.csv", "pack_submission.py"]
        )

    root = Path(__file__).resolve().parents[1]

    sources = [
        *sorted((root / "ranking").glob("*.py")),
        Path(__file__).resolve(),
        root / "uv.lock",
        root / "pyproject.toml",
    ]

    summary = {
        "stage": stage,
        "source_sha256": {
            str(path.relative_to(root)): digest(path)
            for path in sources
        },
        "inputs": {
            name: digest(data / name)
            for name in inputs
        },
    }

    if stage == "pack":
        models, result = make_submission(data, folder)
    else:
        models, result = evaluate(
            stage,
            data,
            folder,
        )

    summary = {
        **summary,
        **result,
        "parameters": [
            model.get_params()
            for model in models
        ],
        "prediction_trees": PREDICT_TREES,
        "features": models[0].feature_names_,
        "elapsed_seconds": perf_counter() - started,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 1024),
    }

    report = json.dumps(summary, indent=2)
    (folder / "summary.json").write_text(report, encoding="utf-8")
    print(report)

    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "stage",
        choices=["tune", "control", "pack"],
        help="tune evaluates day 3, control evaluates day 4, pack trains on days 0-4 and writes a local submission",
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
    )

    args = parser.parse_args()
    main(args.stage, args.data)
