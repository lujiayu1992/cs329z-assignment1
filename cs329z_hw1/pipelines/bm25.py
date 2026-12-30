from cs329z_hw1.tokenizer import tokenize
from typing import TypedDict, Dict, List, Set, Tuple
from collections import Counter

import math

K_1 = 1.5
B = 0.75


# 1. We define a clear Type Schema documenting exactly what bm25_build returns
class BM25IndexSchema(TypedDict):
    inverted_index: Dict[str, List[int]]
    doc_lens: Dict[int, int]
    doc_term_counts: Dict[int, Dict[str, int]]
    N: int
    avgdl: float


def bm25_build(docs: list[str]) -> BM25IndexSchema:
    inverted_index = {}  # term -> list of doc_ids (the index entries)
    doc_lens = {}  # doc_id -> length
    doc_term_counts = {}  # doc_id -> {term: count}
    for doc_id, text in enumerate(docs):
        encoded = tokenize(text)
        doc_lens[doc_id] = len(encoded)
        doc_term_counts[doc_id] = dict(Counter(encoded))
        for token in set(encoded):
            if token not in inverted_index:
                inverted_index[token] = []
            inverted_index[token].append(doc_id)
    return {
        "inverted_index": inverted_index,
        "doc_lens": doc_lens,
        "doc_term_counts": doc_term_counts,
        "N": len(docs),
        "avgdl": sum(doc_lens.values()) / len(docs) if docs else 0.0,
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
    doc_ids_covered = {
        doc_id
        for token in unique_tokens
        if token in bm25_index["inverted_index"]
        for doc_id in bm25_index["inverted_index"][token]
    }
    scores = {
        i: s
        for i in doc_ids_covered
        if (s := score(bm25_index, unique_tokens, i)) > 0.0
    }
    sorted_scores = dict(sorted(scores.items(), key=lambda item: (-item[1], item[0])))
    return list(sorted_scores.items())[:k]


def score(bm25_index: BM25IndexSchema, unique_tokens: Set[str], doc_id: int) -> float:
    score = 0.0
    N = bm25_index["N"]
    for token in unique_tokens:
        n_t = 0
        if token in bm25_index["inverted_index"]:
            n_t = len(bm25_index["inverted_index"][token])
        idf = math.log((N - n_t + 0.5) / (n_t + 0.5) + 1)
        f_td = 0
        if token in bm25_index["doc_term_counts"][doc_id]:
            f_td = bm25_index["doc_term_counts"][doc_id][token]
        if f_td > 0:
            numerator = f_td * (K_1 + 1)
            denominator = f_td + K_1 * (
                1 - B + B * (bm25_index["doc_lens"][doc_id] / bm25_index["avgdl"])
            )
            score += idf * (numerator / denominator)
    return score
