import numpy as np

from ranking.hybrid.spread import adjust


def test_spread_penalizes_disagreement_after_per_search_scaling():

    starts = np.array([0, 2, 4, 5])
    sizes = np.array([2, 2, 1, 2])
    ref = np.array([3.0, 2.0, 0.7, -0.5, 0.4, 1.0, 2.0])

    raw = np.array(
        [
            [1.0, 9.0, 8.0],
            [2.0, 11.0, 4.0],
            [9.0, 20.0, 2.0],
            [8.0, 10.0, 1.0],
            [0.0, 9.0, -100.0],
            [5.0, 0.0, 6.0],
            [5.0, 6.0, 6.0],
        ]
    )

    corrected = adjust(
        ref,
        raw,
        starts,
        sizes,
    )

    expected = ref - 0.15 * np.array(
        [
            np.sqrt(8) / 3,
            np.sqrt(8) / 3,
            0,
            0,
            0,
            np.sqrt(2) / 3,
            np.sqrt(2) / 3,
        ]
    )

    np.testing.assert_allclose(
        corrected,
        expected,
        rtol=0,
        atol=1e-14,
    )

    transformed = raw * np.array([10.0, 0.5, 2.0]) + np.array([2.0, -3.0, 7.0])

    np.testing.assert_allclose(
        adjust(
            ref,
            transformed,
            starts,
            sizes,
        ),
        expected,
    )

    idx = [1, 0, 2, 3, 4, 6, 5]

    np.testing.assert_allclose(
        adjust(
            ref[idx],
            raw[idx],
            starts,
            sizes,
        ),
        expected[idx],
    )

    np.testing.assert_allclose(
        adjust(
            ref,
            raw[:, ::-1],
            starts,
            sizes,
        ),
        expected,
    )

    raw[0, 0] = np.nan

    with np.testing.assert_raises(AssertionError):
        adjust(
            ref,
            raw,
            starts,
            sizes,
        )
