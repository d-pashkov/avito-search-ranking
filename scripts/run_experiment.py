import argparse
import json
import resource
import sys
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import catboost
import duckdb
import numpy as np
from catboost import Pool

from ranking.data import load_table
from ranking.experiment import (
    load_split,
    select_trees,
)
from ranking.features import (
    BASE_FEATURES,
    CATEGORICAL_FEATURES,
    build_features,
)
from ranking.metrics import ndcg_at_10
from ranking.models import (
    fit_model,
    select_pair_rows,
)


VARIANTS = ["b1", "b2"]


def main(variant):

    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant!r}")

    started = perf_counter()

    with duckdb.connect() as db:
        load_table(
            connection=db,
            path=Path("data/train.csv.gz"),
            name="train",
        )

        run = load_split(
            db,
            stage="tune",
            feature_columns=BASE_FEATURES,
        )

    loaded = perf_counter()
    train = build_features(run.train)
    valid = build_features(run.validation)

    baseline = ndcg_at_10(
        prepared=run.evaluation,
        scores=valid["pctr"].to_numpy(dtype=np.float64),
    )

    if baseline.mean is None:
        raise ValueError("No searches with actions to evaluate")

    pool = Pool(data=valid, cat_features=list(CATEGORICAL_FEATURES))

    target = run.train_target
    group_id = None

    if variant == "b2":
        train, target, group_id = select_pair_rows(
            features=train,
            target=target,
            starts=run.train_starts,
        )

    fit_start = perf_counter()

    model = fit_model(
        features=train,
        target=target,
        group_id=group_id,
    )

    fitted = perf_counter()

    period = 20

    best = select_trees(
        model=model,
        validation=pool,
        evaluation=run.evaluation,
        period=period,
        include_rmse=variant == "b1",
    )

    selected = perf_counter()

    scores = model.predict(
        pool,
        ntree_end=best.trees,
        thread_count=4,
    )

    predicted = perf_counter()
    check = ndcg_at_10(prepared=run.evaluation, scores=scores)

    by_search = baseline.by_search.rename(columns={"ndcg": "pctr"})
    selected_scores = best.result.by_search

    if (
        not by_search["search_id"].equals(selected_scores["search_id"]) or
        not by_search["search_id"].equals(check.by_search["search_id"])
    ):
        raise ValueError("Expected identical search IDs in the same order")

    by_search[variant] = selected_scores["ndcg"]

    np.testing.assert_allclose(
        check.by_search["ndcg"],
        by_search[variant],
        rtol=0,
        atol=1e-12,
    )

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    summary = {
        "variant": variant,
        "catboost": catboost.__version__,
        "days": run.split._asdict(),
        "features": BASE_FEATURES,
        "categorical": CATEGORICAL_FEATURES,
        "parameters": model.get_params(),
        "period": period,
        "selected_trees": best.trees,
        "source_rows": len(run.train),
        "train_rows": len(train),
        "validation_rows": len(valid),
        "active_searches": len(by_search),
        "pctr": baseline.mean,
        variant: best.result.mean,
        "delta": best.result.mean - baseline.mean,
        "load_seconds": loaded - started,
        "prepare_seconds": fit_start - loaded,
        "fit_seconds": fitted - fit_start,
        "selection_seconds": selected - fitted,
        "predict_seconds": predicted - selected,
        "elapsed_seconds": predicted - started,
        "peak_rss_mib": peak_rss
        / (2**20 if sys.platform == "darwin" else 1024),
    }

    Path("runs").mkdir(exist_ok=True)
    folder = Path(mkdtemp(dir="runs", prefix=f"{variant}-"))
    report = json.dumps(summary, indent=2)
    (folder / "summary.json").write_text(report, encoding="utf-8")
    best.history.to_csv(folder / "history.csv", index=False)

    by_search.to_csv(folder / "by_search.csv", index=False)

    print(best.history.to_string(index=False, float_format="{:.8f}".format))
    print(report)
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=VARIANTS)
    main(parser.parse_args().variant)
