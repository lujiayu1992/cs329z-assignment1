from cs329z_hw1.tokenizer import tokenize
from typing import TypedDict, Dict, List, Set, Tuple
from collections import Counter, defaultdict
from math import log1p

import math

K_1 = 1.5
B = 0.75


# 1. We define a clear Type Schema documenting exactly what bm25_build returns
class BM25IndexSchema(TypedDict):
    # Maps each term to a list of (doc_id, precomputed_bm25_score_contribution)
    weighted_postings: Dict[str, List[Tuple[int, float]]]
    N: int
    avgdl: float


def bm25_build(docs: list[str]) -> BM25IndexSchema:
    inverted_index = {}  # term -> list of doc_ids (the index entries)
    doc_lens = {}  # doc_id -> length
    doc_term_counts = {}  # doc_id -> {term: count}
    raw_postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    for doc_id, text in enumerate(docs):
        tokens = tokenize(text)
        doc_lens[doc_id] = len(tokens)
        for token, count in Counter(tokens).items():
            raw_postings[token].append((doc_id, count))

    N = len(docs)
    avgdl = sum(doc_lens.values()) / len(docs) if docs else 0.0

    idf = {
        term: log1p((N - len(entries) + 0.5) / (len(entries) + 0.5))
        for term, entries in raw_postings.items()
    }

    # 3. Precompute document length normalization factors
    length_norms = [
        K_1 * (1.0 - B + B * (dl / avgdl)) if avgdl else K_1 * (1.0 - B)
        for dl in doc_lens.values()
    ]

    # 4. Precompute exact BM25 weights for each posting entry
    k1_plus_1 = K_1 + 1
    weighted_postings: Dict[str, List[Tuple[int, float]]] = {}

    for term, entries in raw_postings.items():
        scaled_idf = idf[term] * k1_plus_1
        weighted_postings[term] = []
        # We unpack 'f_td' (the term frequency in the current document) instead of 'count'
        for doc_id, f_td in entries:
            # Retrieve the precomputed length normalization factor for this document
            doc_len_norm = length_norms[doc_id]

            # Calculate the static weight using the standard formula:
            # idf * ( f_td * (K_1 + 1) / (f_td + length_norm) )
            weight = (scaled_idf * f_td) / (f_td + doc_len_norm)
            weighted_postings[term].append((doc_id, weight))

    return {
        "weighted_postings": weighted_postings,
        "N": N,
        "avgdl": avgdl,
    }


def bm25_search(
    bm25_index: BM25IndexSchema, query: str, k: int
) -> list[tuple[int, float]]:
    """
    Searches the pre-built BM25 index for the top k matching documents.

    Args:
        bm25_index: The precalculated dictionary containing corpus statistics and postings lists.
        query: The raw search string.
        k: The maximum number of documents to return.

    Returns:
        A list of up to k tuples containing (doc_id, score), sorted descending by score
        with ties broken ascending by doc_id.
    """
    unique_tokens = set(tokenize(query))
    scores: Dict[int, float] = defaultdict(float)
    postings = bm25_index["weighted_postings"]
    for token in unique_tokens:
        if token in postings:
            for doc_id, weight in postings[token]:
                scores[doc_id] += weight
    sorted_scores = dict(sorted(scores.items(), key=lambda item: (-item[1], item[0])))
    return list(sorted_scores.items())[:k]
