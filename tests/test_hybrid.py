import math

import numpy as np
import pandas as pd
import pytest
import torch

from ranking.hybrid import (
    fit,
    network,
)
from ranking.hybrid.lexical import (
    columns,
    pair_features,
)
from ranking.hybrid.source import days


def test_hybrid_windows():

    assert days("early") == ([0], [2])
    assert days("tune") == ([0, 1], [3])
    assert days("control") == ([0, 1, 2], [4])
    assert days("pack") == (list(range(5)), list(range(8, 13)))

    with pytest.raises(ValueError):
        days("unknown")


def test_query_words_and_numbers():

    names = " ".join(columns.values()).split()

    row = dict(
        zip(
            names,
            pair_features("Ёлка 12", "елка[скрыто]12 45"),
            strict=True,
        )
    )

    assert row["coverage"] == 1
    assert row["precision"] == pytest.approx(2 / 3)
    assert row["matched_numbers"] == 1
    assert row["extra_numbers"] == 1
    assert row["numbers_exact"] == 0


def test_hybrid_training_filters_only_complete_constant_groups(monkeypatch):

    labels = pd.DataFrame(
        {
            "day": [0, 0, 0, 1, 1, 3, 3, 3],
            "search_id": list("AAABBCCD"),
            "item_id": list("12312121"),
            "target": [0, 3, 1, 1, 1, 0, 0, 3],
        }
    )

    monkeypatch.setattr(
        fit,
        "read_block",
        lambda name: labels,
    )

    first = fit.split("tune")
    labels.loc[5:, "target"] = [3, 1, 0]
    second = fit.split("tune")

    for key in first:
        np.testing.assert_array_equal(first[key], second[key])

    assert first["rows"].tolist() == [0, 1, 2, 5, 6, 7]
    assert first["sizes"].tolist() == [3]
    assert first["valid_sizes"].tolist() == [2, 1]


def test_batch_order_and_listwise_probabilities():

    sizes = np.array([3, 2])

    rows, groups = network.indexes(
        np.array([0, 3]),
        sizes,
        np.array([1, 0]),
    )

    assert rows.tolist() == [3, 4, 0, 1, 2]
    assert groups.tolist() == [0, 0, 1, 1, 1]
    scores = torch.tensor([1000.0, 1000.0, 0.0, math.log(2), 0.0])

    probability = network.log_probs(
        scores,
        groups,
        2,
    ).exp()

    np.testing.assert_allclose(
        probability.numpy(), [0.5, 0.5, 0.25, 0.5, 0.25]
    )

    gain = network.ideal_gain(np.array([0, 3, 1, 0, 1]), sizes)
    np.testing.assert_allclose(gain, [3 + 1 / math.log2(3)] * 3 + [1, 1])


def test_standardization_uses_only_training_rows():

    train = pd.DataFrame(
        {
            "category": [2, 2],
            "location_id": [1, 1],
            "price": [0, 3],
            "x": [0, 2],
        }
    )

    future = train.copy()
    future["x"] = [1000, np.nan]
    first, validation, names = network.design(train, future)
    second, _, _ = network.design(train, train)
    assert names == ["price", "x"]
    assert torch.equal(first, second)
    np.testing.assert_allclose(first.numpy(), [[-1, -1], [1, 1]])
    assert validation[:, 1].tolist() == [5, -1]


def test_incomplete_weights_fail_without_replacing_files(tmp_path):

    from ranking.hybrid.weights import load

    path = tmp_path / "e5" / "config.json"

    with pytest.raises(RuntimeError, match="config.json"):
        load(tmp_path, ["e5"])

    path.parent.mkdir()
    path.write_text("invalid")

    with pytest.raises(RuntimeError, match="config.json"):
        load(
            tmp_path,
            ["e5"],
            download=True,
        )

    assert path.read_text() == "invalid"


def test_training_projection_ignores_unseen_titles():

    from ranking.hybrid.projection import basis

    matrix = np.random.default_rng(42).standard_normal((100, 32))
    ids = np.array([*range(80), -1, 0, 3])
    first = basis(matrix, ids)
    matrix[80:] = 9999
    second = basis(matrix, ids)

    for left, right in zip(
        first,
        second,
        strict=True,
    ):
        np.testing.assert_array_equal(left, right)

    np.testing.assert_allclose(
        first[0],
        matrix[:80].mean(axis=0),
        atol=1e-6,
    )

    with pytest.raises(ValueError, match="training title"):
        basis(matrix, np.array([-1]))


def test_similarity_excludes_the_current_candidate():

    from ranking.hybrid.semantic import affinity

    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    weights = np.array([1.0, 0.0, 1.0, 1.0])

    result = affinity(
        vectors,
        weights,
        np.array([0, 3]),
        np.array([3, 1]),
    )

    np.testing.assert_allclose(result, [1, 0, 1, 0])


def test_calibrated_weights_are_local_to_each_search():

    ctx = {
        "valid_starts": np.array([0, 2]),
        "valid_sizes": np.array([2, 1]),
    }

    result = fit.calibrated(
        np.array([1.0, 3.0, 100.0]),
        np.array([0.1, 0.3, 1.0]),
        ctx,
    )

    np.testing.assert_allclose(result, [-1.25, 1.25, 0])


def test_semantic_branches_use_different_tree_predictions(monkeypatch):

    context = {
        "valid_starts": np.array([0]),
        "valid_sizes": np.array([2]),
    }

    def tree_scores(
            ctx,
            blocks,
            configs,
            limit
    ):

        assert limit == 320 and blocks.endswith("cross")

        return np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])[:, : len(configs)]

    def network_scores(
            ctx,
            blocks,
            seeds
    ):

        assert seeds == (42, 17, 103)
        if blocks.endswith("projected_e5"):
            return np.array([2.0, 0.0])

        return np.array([0.0, 2.0])

    monkeypatch.setattr(
        fit,
        "tree_scores",
        tree_scores,
    )

    monkeypatch.setattr(
        fit,
        "network_scores",
        network_scores,
    )

    results = fit.semantic_scores(context, "both")
    np.testing.assert_allclose(results["projection"], [-1.75, 1.75])
    np.testing.assert_allclose(results["direct"], [-8.25, 8.25])
    np.testing.assert_allclose(results["both"], [-5, 5])

    for name in ("projection", "direct"):
        single = fit.semantic_scores(context, name)
        assert list(single) == [name]
        np.testing.assert_array_equal(single[name], results[name])


def test_revisit_changes_only_searches_with_previous_views():

    ctx = {
        "valid_starts": np.array([0, 2, 4]),
        "valid_sizes": np.array([2, 2, 1]),
    }

    scores = np.array([2.0, 6.0, 2.0, 6.0, 3.0])
    fallback = np.array([9.0, 0.0, 9.0, 0.0, 1.0])
    views = np.array([0.0, 0.0, 1.0, 0.0, 0.0])

    result = fit.adjust_revisit(
        scores,
        fallback,
        ctx,
        views,
    )

    np.testing.assert_array_equal(result, [-1.0, 1.0, 0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="views"):
        fit.adjust_revisit(
            scores,
            fallback,
            ctx,
            views[:-1],
        )


def test_buyer_features_respect_searches_and_missing_history():

    from ranking.hybrid.buyer import buyer_features

    frame = pd.DataFrame(
        {
            "search_id": ["01", "01", "01", "02"],
            "price": [99, 199, 100, 19],
            "pctr": [0.2, 0.1, 0.4, 0.3],
            "item_age_days": [3, 0.5, 1, 2],
            "user_logcat_median_view_price_7d": [99, 99, np.nan, 99],
            "user_logcat_view_share_7d": [0.5, 0.5, 0, 0.5],
            "user_logcat_views_7d": [4, 4, 0, 4],
            "user_views_7d": [8, 8, 8, 8],
            "user_item_views_7d": [2, 0, 0, 1],
            "user_item_hours_since_view": [24, np.nan, np.nan, 36],
            "user_logcat_hours_since_view": [24, 24, np.nan, 24],
        }
    )

    wallet, reactions, profiles = buyer_features(frame)

    assert wallet.price_equal.iloc[0] == 1
    assert wallet.price_above_budget.iloc[1] == pytest.approx(math.log(2))
    assert np.isnan(wallet.price_affordable.iloc[2])
    assert wallet.fraction_in_budget.tolist() == [0.5, 0.5, 0.5, 1]
    assert wallet.budget_soft_rank.iloc[3] == pytest.approx(1)
    assert reactions.new_or_repeat.tolist() == [1, 0.5, 0, 1]
    assert reactions.prior_view_share.iloc[0] == 0.5
    assert reactions.recent_views.iloc[0] == pytest.approx(2 * math.exp(-0.5))
    assert reactions.seen_last_in_category.tolist() == [1, 0, 0, 0]
    assert profiles.profile_open.tolist() == [1, 0.5, 1, 1]
    assert profiles.profile_seen.tolist() == [1, 1, 0, 1]
    assert profiles.profile_fraction.tolist() == [2 / 3, 2 / 3, 1 / 3, 1]

    frame.loc[3, "price"] = 9999
    changed = buyer_features(frame)

    for before, after in zip(
        (wallet, reactions, profiles),
        changed,
        strict=True,
    ):
        pd.testing.assert_frame_equal(before.iloc[:3], after.iloc[:3])

    assert changed[0].fraction_in_budget.iloc[3] == 0


@pytest.mark.parametrize(
    ("model", "expected_seeds"),
    [
        ("buyer", (42, 17, 103)),
        ("buyer9", (42, 17, 103, 7, 2026, 123, 1001, 128, 2027)),
    ],
)
def test_buyer_replaces_only_the_direct_network(
        monkeypatch,
        model,
        expected_seeds
):

    ctx = {
        "valid_starts": np.array([0]),
        "valid_sizes": np.array([2]),
    }

    def predict(
            context,
            blocks,
            seeds
    ):

        assert context is ctx
        if blocks.endswith("projected_e5"):
            assert seeds == (42, 17, 103)

            return np.array([2.0, 0.0])

        assert seeds == expected_seeds
        assert blocks.endswith("cross wallet reactions profiles")

        return np.array([4.0, 0.0])

    monkeypatch.setattr(
        fit,
        "tree_scores",
        lambda *args: np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
    )

    monkeypatch.setattr(
        fit,
        "network_scores",
        predict,
    )

    scores = fit.semantic_scores(ctx, model)
    np.testing.assert_allclose(scores["projection"], [-1.75, 1.75])
    np.testing.assert_allclose(scores["buyer_semantic"], [-3.875, 3.875])
