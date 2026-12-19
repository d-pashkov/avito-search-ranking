import duckdb
import numpy as np
import pandas as pd

from ranking.hybrid.blocks import save


def compute(
        frame,
        tfidf,
        bm
):

    key = frame.search_id
    price = np.log1p(frame.price)
    age = np.log1p(frame.item_age_days)
    ctr = frame.pctr
    sizes = ctr.groupby(key, sort=False).transform("size")
    title_ids = frame.title.fillna("").factorize()[0]

    def by_group(x):

        return x.groupby(key, sort=False)

    def center(x):

        return x - by_group(x).transform("median")

    def zscore(x):

        means = by_group(x).transform("mean")

        return (x - means) / (by_group(x).transform("std").fillna(0) + 1e-6)

    def pct(x):

        return by_group(x).rank(pct=True)

    def top(x):

        return by_group(x).transform("max") - x

    def repeats(x):

        return ctr.groupby([key, x], sort=False).transform("size")

    ctr_max = by_group(ctr).transform("max")

    save(
        "rel",
        pd.DataFrame(
            {
                "price_position": pct(frame.price),
                "pctr_position": pct(frame.pctr),
                "price_gap": price
                - np.log1p(by_group(frame.price).transform("median")),
                "pctr_gap": center(frame.pctr),
            }
        ),
    )

    save(
        "competition",
        pd.DataFrame(
            {
                "group_size": sizes,
                "ctr_to_best": ctr_max - ctr,
                "ctr_to_best_ratio": ctr / (ctr_max + 1e-5),
                "ctr_z": zscore(ctr),
                "ctr_top_index": by_group(ctr).rank(
                    method="min", ascending=False
                ),
                "ctr_spread": by_group(ctr).transform("std").fillna(0),
            }
        ).astype("float32"),
    )

    save(
        "age",
        pd.DataFrame(
            {
                "age_rank": pct(age),
                "age_center": center(age),
                "age_z": zscore(age),
                "age_min": age - by_group(age).transform("min"),
                "age_similarity": center(age).abs(),
            }
        ).astype("float32"),
    )

    save(
        "pricing",
        pd.DataFrame(
            {
                "price_dist": center(price).abs(),
                "price_z": zscore(price),
                "price_repeats": repeats(frame.price),
                "price_round": np.select(
                    [
                        frame.price == 0,
                        frame.price % 10000 == 0,
                        frame.price % 1000 == 0,
                        frame.price % 100 == 0,
                        frame.price % 10 == 0,
                    ],
                    [5, 4, 3, 2, 1],
                    0,
                ),
                "title_repeats": repeats(title_ids),
                "price_title_gap": price
                - price.groupby([key, title_ids], sort=False).transform(
                    "median"
                ),
                "price_title_rank": price.groupby(
                    [key, title_ids], sort=False
                ).rank(pct=True),
            }
        ).astype("float32"),
    )

    save(
        "textrel",
        pd.DataFrame(
            {
                "tfidf_rank": pct(tfidf),
                "tfidf_to_best": top(tfidf),
                "tfidf_z": zscore(tfidf),
                "bm_rank": pct(bm),
                "bm_to_best": top(bm),
                "bm_z": zscore(bm),
            }
        ).astype("float32"),
    )

    median = frame.user_logcat_median_view_price_7d
    gap = (np.log1p(median) - price).abs()
    recent = frame.user_item_hours_since_view
    seen = frame.user_item_views_7d.gt(0).astype(float)
    share = frame.user_logcat_view_share_7d

    save(
        "personal",
        pd.DataFrame(
            {
                "budget_distance": gap,
                "budget_rank": pct(gap),
                "budget_excess": gap - by_group(gap).transform("min"),
                "price_level_match": (
                    pct(price)
                    - by_group(pct(price).where(price <= np.log1p(median)))
                    .transform("max")
                    .fillna(0)
                )
                .abs()
                .where(median.notna()),
                "seen_in_group": by_group(seen).transform("sum"),
                "last_seen_rank": pct(recent),
                "category_rank": pct(share.fillna(0)),
                "category_match": top(share.fillna(0)),
                "category_time_rank": pct(
                    frame.user_logcat_hours_since_view.fillna(1000)
                ),
                "personal_views_share": frame.user_item_views_7d
                / (1 + frame.user_views_7d),
            }
        ).astype("float32"),
    )


if __name__ == "__main__":
    frame = duckdb.execute(
        "SELECT search_id,price,item_age_days,pctr,title,user_logcat_median_view_price_7d,user_item_hours_since_view,user_item_views_7d,user_logcat_view_share_7d,user_logcat_hours_since_view,user_views_7d FROM 'split.parquet'"
    ).df()

    tf = duckdb.execute("SELECT * FROM 'features/tfidf.parquet'").df().tfidf
    bm = duckdb.execute("SELECT * FROM 'features/bm25.parquet'").df().bm25

    compute(
        frame,
        tf,
        bm,
    )
