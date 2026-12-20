import numpy as np
import pandas as pd

from ranking.hybrid.close import (
    refine,
    title_center,
)
from ranking.hybrid.comparable import (
    comparisons,
    lexical,
)
from ranking.hybrid.price import (
    extra_inputs,
    merge,
)


def test_price_comparisons_stay_within_each_search():

    table = pd.DataFrame(
        {
            "price": [9, 99, 999, 99, 5],
            "pctr": [0.25, 0.1, 0.4, 0.45, 0.25],
            "pctr_position": [0.50, 0.25, 0.75, 1, 1],
            "tfidf": [0.6, 1, 0.2, 0.3, 0.2],
            "bm25": [3, 1, 3, 2, 7],
            "price_vs_user_logcat_median_7d": [-0.6, 0.2, 0.8, 0.2, np.nan],
            "item_age_days": [1, 2, 3, 4, 0],
            "user_item_views_7d": [1, 0, 0, 0, 0],
        }
    )

    sizes = np.array([4, 1])
    titles = np.array(["A", "A", "B", "A", "A"])

    result = comparisons(
        table,
        titles,
        sizes,
    )

    log = np.log(10.0)

    np.testing.assert_allclose(
        result.text_deviation,
        [-0.5 * log, 0.5 * log, 1.5 * log, 0.5 * log, 0],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        result.pctr_deviation,
        [-1.5 * log, -0.5 * log, 0.5 * log, -0.5 * log, 0],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        result.view_absolute,
        [0, log, 2 * log, log, np.nan],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        result.budget_delta,
        [0.4, 0, 0.6, 0, np.nan],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        result.cost_ctr,
        [0, -0.175, 0, 0.175, 0],
        atol=1e-6,
    )

    np.testing.assert_allclose(result.pct_bm, [0.875, 0.25, 0.875, 0.5, 1.0])
    np.testing.assert_array_equal(result.copies_pair, [1, 2, 1, 2, 1])
    np.testing.assert_array_equal(result.copies_name, [3, 3, 1, 3, 1])
    permutation = [3, 1, 2, 0, 4]

    shuffled = comparisons(
        table.iloc[permutation].reset_index(drop=True),
        titles[permutation],
        sizes,
    )

    np.testing.assert_allclose(
        result.iloc[permutation],
        shuffled,
        atol=1e-6,
    )

    updated = table.copy()
    updated.loc[4, "price"] = 1_000_000

    np.testing.assert_allclose(
        result.iloc[:4],
        comparisons(
            updated,
            titles,
            sizes,
        ).iloc[:4],
    )


def test_aliases_and_model_numbers():

    x = lexical(
        ["самсунг A55", "самсунг A55", "телефон", "55"],
        ["Samsung a55 [скрыто]", "Samsung A54", "телефон", "нет"],
        [3, 1],
    )

    np.testing.assert_array_equal(x.num_present, [1, 0, 0, 0])
    np.testing.assert_array_equal(x.num_conflict, [0, 1, 0, 0])
    np.testing.assert_array_equal(x.same_title, [1, 0, 1, 0])
    np.testing.assert_allclose(x.share_query, [1, 2 / 3, 1, 0])
    np.testing.assert_allclose(x.avg_extra, [0, 1 / 3, 0, 1])
    np.testing.assert_allclose(x.avg_token, [5 / 9, 5 / 9, 1 / 3, 1])


def test_price_scaling_uses_only_training_rows():

    x = pd.DataFrame(
        {
            "first": [1.0, 3.0, 5.0, 8.0],
            "second": [0.0, np.nan, 1.0, 2.0],
        }
    )

    reference = extra_inputs(x, 2).numpy()
    x.loc[2:, "first"] = np.nan
    updated = extra_inputs(x, 2).numpy()
    assert reference.shape == updated.shape == (4, 3)
    np.testing.assert_array_equal(reference[:2], updated[:2])
    np.testing.assert_allclose(reference[:, 0], [-1, 1, 3, 5])


def test_price_fallback_and_title_bonus():

    sizes = np.array([2, 2, 1])

    ctx = {
        "valid_starts": np.array([0, 2, 4]),
        "valid_sizes": sizes,
    }

    base = np.array([-1.0, 1.0, -1.0, 1.0, 0.0])
    views = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    bonus = np.array([0.25, 0.0, 0.1, 0.0, 0.0])

    raw = {
        "buyer9": base,
        "plain": base,
        "semantic_tree": base / 20,
        "projection": base,
        "plain_neural": base,
        "close": base + bonus,
    }

    first = merge(
        ctx,
        tree=-base,
        net=base,
        views=views,
        **raw,
    )

    np.testing.assert_allclose(first, [-0.75, 1, 0.1, 0, 0])

    second = merge(
        ctx,
        tree=base,
        net=base,
        views=views,
        **raw,
    )

    np.testing.assert_allclose(second, base + bonus)


def test_close_uses_training_center_and_first_top_item():

    frame = pd.DataFrame(
        {
            "search_id": ["01", "01", "01", "02", "03", "03"],
            "item_id": ["01", "02", "03", "01", "07", "08"],
        }
    )

    scores = np.array([1.0, 0.9, 0.7, 0.1, 0.3, 0.2])
    ids = np.array([0, 1, 2, 0, -1, 2])
    vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 0]], dtype=np.float16)
    sample = np.array([0, 1, -1])
    center = title_center(vectors, sample)
    updated = vectors.copy()
    updated[2] = 17
    np.testing.assert_array_equal(center, title_center(updated, sample))
    zero = title_center(vectors, np.array([-1]))

    actual = refine(
        frame=frame,
        scores=scores,
        vectors=vectors,
        ids=ids,
        center=zero,
    )

    np.testing.assert_allclose(actual, [1.0, 1.15, 0.7, 0.1, 0.3, 0.2])
    tied = scores.copy()
    tied[1] = tied[0]

    second = refine(
        frame=frame,
        scores=tied,
        vectors=vectors,
        ids=ids,
        center=zero,
    )

    np.testing.assert_allclose(second[:2], [1.0, 1.25])
