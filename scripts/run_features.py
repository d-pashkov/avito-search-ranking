import json
import resource
import sys
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import duckdb
import numpy as np
from catboost import Pool

from ranking.data import load_table
from ranking.experiment import load_split
from ranking.features import (
    BASE_FEATURES,
    CATEGORICAL_FEATURES,
    HISTORY_FEATURES,
    RANKING_COLUMNS,
    build_ranking_features,
)
from ranking.metrics import ndcg_at_10
from ranking.models import (
    fit_model,
    select_pair_rows,
)
from ranking.text import fit_text


RELATIVE = ("price_position", "pctr_position", "price_gap", "pctr_gap")
CONTEXT = (*BASE_FEATURES, *RELATIVE, *HISTORY_FEATURES)

FEATURE_SETS = {
    "b2": BASE_FEATURES,
    "tfidf": (*BASE_FEATURES, "tfidf"),
    "relative": (*BASE_FEATURES, *RELATIVE, "tfidf"),
    "history": (*CONTEXT, "tfidf"),
    "bm25": (*CONTEXT, "tfidf", "bm25"),
}

TREES = 80


def main():

    started = perf_counter()

    with duckdb.connect(config={"threads": 4}) as db:
        load_table(
            db,
            Path("data/train.csv.gz"),
            "train",
        )

        run = load_split(
            db,
            stage="tune",
            feature_columns=RANKING_COLUMNS,
        )

    loaded = perf_counter()
    text_model = fit_text(run.train)
    train = build_ranking_features(run.train, text_model)
    valid = build_ranking_features(run.validation, text_model)
    del text_model

    train, labels, groups = select_pair_rows(
        train,
        run.train_target,
        run.train_starts,
    )

    baseline = ndcg_at_10(run.evaluation, valid["pctr"].to_numpy())
    if baseline.mean is None:
        raise ValueError("No searches with actions to evaluate")

    by_search = baseline.by_search.rename(columns={"ndcg": "pctr"})
    prepared = perf_counter()
    Path("runs").mkdir(exist_ok=True)
    folder = Path(mkdtemp(dir="runs", prefix="features-"))
    print(folder, flush=True)
    results = {}
    previous = baseline.mean

    for name, columns in FEATURE_SETS.items():
        fit_start = perf_counter()

        model = fit_model(
            train[list(columns)],
            labels,
            group_id=groups,
        )

        fitted = perf_counter()

        pool = Pool(
            valid[list(columns)], cat_features=list(CATEGORICAL_FEATURES)
        )

        scores = model.predict(
            pool,
            ntree_end=TREES,
            thread_count=4,
        )

        result = ndcg_at_10(run.evaluation, scores)

        if (
            result.mean is None or
            not by_search["search_id"].equals(result.by_search["search_id"])
        ):
            raise ValueError("Expected identical active searches")

        by_search[name] = result.by_search["ndcg"]

        results[name] = {
            "features": columns,
            "parameters": model.get_params(),
            "ndcg_at_10": result.mean,
            "delta_from_previous": result.mean - previous,
            "fit_seconds": fitted - fit_start,
            "predict_and_evaluate_seconds": perf_counter() - fitted,
        }

        previous = result.mean
        np.save(folder / f"{name}.npy", scores)

        print(
            name,
            result.mean,
            flush=True,
        )

        del model, pool

    summary = {
        "days": run.split._asdict(),
        "prediction_trees": TREES,
        "train_rows": len(train),
        "validation_rows": len(valid),
        "active_searches": len(by_search),
        "pctr": baseline.mean,
        "results": results,
        "load_seconds": loaded - started,
        "prepare_seconds": prepared - loaded,
        "elapsed_seconds": perf_counter() - started,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 1024),
    }

    by_search.to_csv(folder / "by_search.csv", index=False)

    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    return folder


if __name__ == "__main__":
    main()
