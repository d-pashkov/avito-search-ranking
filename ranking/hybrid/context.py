import duckdb
import numpy as np
import pandas as pd

from ranking.hybrid.blocks import save


def weighted_context(
        frame,
        similarity
):

    key = frame.search_id
    log_price = np.log1p(frame.price)
    ctr = frame.pctr
    age = np.log1p(frame.item_age_days)

    def total(x):

        return x.groupby(key, sort=False).transform("sum")

    def relative(
            x,
            weights
    ):

        mass = total(weights) - weights

        return (total(x * weights) - weights * x) / mass.clip(lower=1e-8)

    fields = {}

    for name, strength in [("text", similarity), ("click", ctr)]:
        weights = np.exp(strength.astype(float) * 5)
        budget = relative(log_price, weights)
        fields[name + "_price_offset"] = log_price - budget
        fields[name + "_price_distance"] = (log_price - budget).abs()
        fields[name + "_relative_age"] = age - relative(age, weights)

        fields[name + "_price_dispersion"] = (
            (relative(log_price**2, weights) - budget**2)
            .clip(lower=0)
            .pow(0.5)
        )

    fields["relevant_ctr"] = ctr - relative(
        ctr, np.exp(5.0 * similarity.astype(float))
    )

    fields["popular_similarity"] = similarity - relative(
        similarity, np.exp(5.0 * ctr)
    )

    return pd.DataFrame(fields).astype("float32")


if __name__ == "__main__":
    frame = duckdb.execute(
        "SELECT search_id, pctr, price, item_age_days FROM 'split.parquet'"
    ).df()

    tf = (
        duckdb.execute("SELECT tfidf FROM 'features/tfidf.parquet'").df().tfidf
    )

    save("intent", weighted_context(frame, tf))
