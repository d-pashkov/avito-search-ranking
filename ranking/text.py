import math
import re
from collections import (
    Counter,
    namedtuple,
)
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


TextModel = namedtuple("TextModel", "encoder counts documents average_length")
WORD = re.compile(r"[^\W_]+")


def words(text):

    return WORD.findall(
        text.casefold().replace("ё", "е").replace("[скрыто]", " ")
    )


def fit_text(train):

    texts = pd.concat([train["query"], train["title"]], ignore_index=True)
    corpus = texts.dropna().unique()
    del texts

    encoder = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        min_df=3,
    ).set_params(dtype=np.float32)

    encoder.fit(corpus[corpus != ""])
    del corpus

    counts = Counter()
    documents = 0
    length = 0
    titles = train[["item_id", "title"]].drop_duplicates()["title"]

    for title in titles.dropna():
        tokens = words(title)
        if tokens:
            counts.update(set(tokens))
            documents += 1
            length += len(tokens)

    if not documents:
        raise ValueError("No training titles with words for BM25")

    return TextModel(
        encoder,
        counts,
        documents,
        length / documents,
    )


def tfidf_scores(
        queries,
        titles,
        encoder
):

    size = len(queries)
    scores = np.empty(size, dtype=np.float32)

    for start in range(0, size, 100000):
        stop = min(start + 100000, size)
        texts = np.concatenate([queries[start:stop], titles[start:stop]])
        indices, unique = pd.factorize(texts)
        vectors = encoder.transform(unique)
        left, right = np.split(indices, 2)

        for offset in range(0, len(left), 10000):
            part = slice(offset, offset + 10000)
            products = vectors[left[part]].multiply(vectors[right[part]])
            begin = start + offset
            scores[begin : begin + products.shape[0]] = products.sum(axis=1).A1

        del vectors

    return scores


def bm25_scores(
        queries,
        titles,
        model
):

    k1 = 1.2
    b = 0.75

    @lru_cache(maxsize=24000)
    def weights(query):

        return [
            (
                word,
                math.log((model.documents + 1) / (model.counts[word] + 0.5)),
            )
            for word in dict.fromkeys(words(query))
        ]

    def score(
            query,
            title
    ):

        tokens = words(title)
        norm = k1 * (1 - b + b * len(tokens) / model.average_length)
        total = 0.0

        for word, weight in weights(query):
            frequency = tokens.count(word)
            if frequency:
                total += weight * (k1 + 1) * frequency / (frequency + norm)

        return total

    return np.fromiter(
        (
            score(q, t)
            for q, t in zip(
                queries,
                titles,
                strict=True,
            )
        ),
        dtype=np.float32,
        count=len(titles),
    )
