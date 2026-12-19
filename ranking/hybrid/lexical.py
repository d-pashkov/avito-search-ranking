import re
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from ranking.hybrid.blocks import save

tokenizer = re.compile(r"[^\W_]+")
number = re.compile(r"[0-9]+")

wordmap = str.maketrans(
    {
        "а": "a",
        "б": "b",
        "в": "v",
        "г": "g",
        "д": "d",
        "е": "e",
        "ж": "zh",
        "з": "z",
        "и": "i",
        "й": "i",
        "к": "k",
        "л": "l",
        "м": "m",
        "н": "n",
        "о": "o",
        "п": "p",
        "р": "r",
        "с": "s",
        "т": "t",
        "у": "u",
        "ф": "f",
        "х": "h",
        "ц": "c",
        "ч": "ch",
        "ш": "sh",
        "щ": "sch",
        "ъ": "",
        "ы": "y",
        "ь": "",
        "э": "e",
        "ю": "yu",
        "я": "ya",
    }
)


def normalize(text):

    return " ".join(
        tokenizer.findall(
            text.casefold().replace("ё", "е").replace("[скрыто]", " ")
        )
    )


@lru_cache(maxsize=100000)
def terms(raw):

    text = normalize(raw)
    tokens = text.split()
    numbers = set(number.findall(text))

    return (
        text,
        tokens,
        set(tokens),
        numbers,
        text.replace(" ", "").translate(wordmap),
    )


def pair_features(
        query,
        title
):

    q, qt, qw, qn, qlatin = terms(query)
    t, tt, tw, tn, tlatin = terms(title)
    match = len(qw & tw)
    common_numbers = len(qn & tn)

    return (
        len(q),
        len(t),
        len(qt),
        len(tt),
        len(q) / max(1, len(t)),
        len(tw) / max(1, len(tt)),
        bool(q and t.startswith(q)),
        bool(q and q in t),
        q == t and len(q) > 0,
        match,
        match / max(1, len(qw)),
        match / max(1, len(tw)),
        len(qw) - match,
        len(tw) - match,
        match / max(1, len(tw | qw)),
        len(qn),
        len(tn),
        common_numbers,
        len(qn - tn),
        len(tn - qn),
        len(qn) > 0 and qn == tn,
        fuzz.ratio(q, t),
        fuzz.partial_ratio(q, t),
        fuzz.token_sort_ratio(q, t),
        fuzz.token_set_ratio(q, t),
        fuzz.ratio(qlatin, tlatin),
        fuzz.partial_ratio(qlatin, tlatin),
    )


columns = {
    "length": "query_len title_len query_words title_words length_ratio unique_fraction starts_with includes full_match",
    "words": "intersection coverage precision missing_words extra_words jaccard",
    "numbers": "query_numbers title_numbers matched_numbers missing_numbers extra_numbers numbers_exact",
    "fuzzy": "ratio partial unordered subset latin latin_partial",
}


def main():

    db = duckdb.connect(config={"threads": 2})

    db.execute("""
        CREATE TEMP TABLE data AS
        SELECT row_number() over () - 1 AS pos, coalesce(query,'') q, coalesce(title,'') t FROM 'split.parquet'
    """)

    db.execute("""
        CREATE TEMP TABLE pairs AS
        SELECT row_number() over () - 1 AS i, q, t FROM (SELECT DISTINCT q,t FROM data)
    """)

    inputs = db.sql("SELECT q, t FROM pairs ORDER BY i").df()

    matrix = np.empty(
        (len(inputs), sum(
            len(fields.split())
            for fields in columns.values()
        )),
        dtype=np.float32,
    )

    for i, pair in enumerate(inputs.itertuples(index=False, name=None)):
        matrix[i] = pair_features(*pair)
        if i % 200000 == 0:
            print(i, len(inputs))

    indexes = (
        db.sql("SELECT i FROM data JOIN pairs USING(q,t) ORDER BY pos")
        .df()
        .i.to_numpy()
    )

    assert len(indexes) == db.sql("SELECT count(*) FROM data").fetchall()[0][0]
    offset = 0

    for name, keys in columns.items():
        fields = keys.split()
        subset = matrix[:, offset : offset + len(fields)]
        save(name, pd.DataFrame(subset[indexes], columns=fields))
        offset += len(fields)

    assert offset == matrix.shape[1]


if __name__ == "__main__":
    main()
