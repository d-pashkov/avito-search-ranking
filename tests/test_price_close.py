import numpy as np
import pandas as pd

from ranking.hybrid.close import (
    refine,
    title_center,
)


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
