CATEGORICAL_FEATURES = ("category", "location_id")
BASE_FEATURES = ("pctr", "price", "item_age_days", *CATEGORICAL_FEATURES)


def build_features(frame):

    features = frame.loc[:, list(BASE_FEATURES)].copy()

    for column in CATEGORICAL_FEATURES:
        features[column] = (
            features[column]
            .astype("Int64")
            .astype("string")
            .fillna("__missing__")
        )

    return features
