import duckdb
import numpy as np
import pandas as pd

from ranking.hybrid.blocks import save


def buyer_features(frame):

    key = frame.search_id
    price = np.log1p(frame.price.astype(float))
    budget = np.log1p(frame.user_logcat_median_view_price_7d.astype(float))
    share = frame.user_logcat_view_share_7d.fillna(0).astype(float)
    item_views = frame.user_item_views_7d.fillna(0).astype(float)
    seen = item_views > 0
    category_views = frame.user_logcat_views_7d.fillna(0).astype(float)
    item_hours = frame.user_item_hours_since_view.astype(float)
    category_hours = frame.user_logcat_hours_since_view.astype(float)
    age = frame.item_age_days.astype(float) * 24
    total_views = frame.user_views_7d.fillna(0).astype(float)

    valid = budget.notna() & (budget > 0) & (price > 0)
    gap = (price - budget).where(valid)
    distance = gap.abs()
    by_search = distance.groupby(key, sort=False)

    scale = (
        price.groupby(key, sort=False)
        .transform("std")
        .fillna(0)
        .clip(lower=0.1)
    )

    reliability = (1 - np.exp(-category_views / 5)) * np.sqrt(share)
    preference = np.exp(-distance / 0.35)
    affordable = (gap <= 0).where(valid).astype(float)
    total_preference = preference.groupby(key, sort=False).transform("sum")

    wallet = pd.DataFrame(
        {
            "price_preference": preference,
            "price_equal": (gap == 0).where(valid).astype(float),
            "price_affordable": affordable,
            "price_above_budget": gap.clip(lower=0, upper=2),
            "price_below_budget": (-gap).clip(lower=0, upper=2),
            "budget_scaled": (distance / scale).clip(upper=4),
            "budget_scaled_centered": (
                (distance - by_search.transform("mean")) / scale
            ).clip(-4, 4),
            "budget_soft_rank": preference / total_preference.clip(lower=1e-8),
            "budget_reliability": reliability,
            "budget_trusted_gap": reliability * distance.clip(upper=3),
            "budget_trusted_rank": reliability * by_search.rank(pct=True),
            "fraction_in_budget": affordable.groupby(
                key, sort=False
            ).transform("mean"),
        }
    )

    recent = item_hours.groupby(key, sort=False)

    reactions = pd.DataFrame(
        {
            "already_seen_age": np.log1p((age - item_hours).clip(lower=0)),
            "published_after_category": (age < category_hours)
            .where(category_hours.notna())
            .astype(float),
            "seen_last_in_category": np.isclose(
                item_hours,
                category_hours,
                atol=0.01,
                rtol=0,
            ).astype(float),
            "seen_recency_gap": np.log1p(
                (item_hours - category_hours).clip(lower=0)
            ),
            "seen_recency_rank": (item_hours - recent.transform("min")).clip(
                lower=0
            )
            / 24,
            "prior_view_share": item_views / category_views.clip(lower=1),
            "prior_in_category": np.log1p(
                (category_views - item_views).clip(lower=0)
            ),
            "prior_elsewhere": np.log1p(
                (total_views - category_views).clip(lower=0)
            ),
            "recent_views": item_views * np.exp(-item_hours.fillna(0) / 48),
            "recent_interest": share * np.exp(-category_hours.fillna(0) / 48),
            "new_or_repeat": np.where(
                seen,
                1.0,
                np.where(
                    age < 24,
                    0.5,
                    0.0,
                ),
            ),
            "recent_level": np.exp(-age / 48),
        }
    )

    profile = [
        key,
        category_views,
        category_hours.fillna(-1),
        budget.fillna(-1),
    ]

    mass = price.groupby(profile, sort=False).transform("size")
    total = price.groupby(key, sort=False).transform("size")
    part = mass / total

    profiles = pd.DataFrame(
        {
            "profile_fraction": part,
            "profile_weight": share / part.clip(lower=0.05),
            "profile_open": frame.pctr.groupby(profile, sort=False).rank(
                pct=True
            ),
            "profile_price": price.groupby(profile, sort=False).rank(pct=True),
            "profile_budget": distance.groupby(profile, sort=False).rank(
                pct=True
            ),
            "profile_seen": seen.groupby(profile, sort=False).transform("sum"),
            "profile_user": category_views.groupby(key, sort=False).rank(
                pct=True
            ),
            "profile_recent": category_hours.groupby(key, sort=False).rank(
                pct=True
            ),
            "profile_interest": share
            - share.groupby(key, sort=False).transform("mean"),
        }
    )

    return wallet, reactions, profiles


if __name__ == "__main__":
    raw = duckdb.execute("""
        SELECT search_id,price,pctr,item_age_days,COLUMNS('^user_')
        FROM 'split.parquet'
    """).df()

    for name, data in zip(
        ["wallet", "reactions", "profiles"],
        buyer_features(raw),
        strict=True,
    ):
        block = data.astype("float32")
        if len(block) != len(raw) or np.isinf(block.to_numpy()).any():
            raise ValueError(f"Invalid buyer features in {name}")

        save(name, block)
