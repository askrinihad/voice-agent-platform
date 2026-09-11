"""
Hybrid retrieval = dense (semantic) search + BM25 (exact keyword) search,
combined via Reciprocal Rank Fusion (RRF). Dense search alone can miss
exact rare terms (drug names, specific codes) that a keyword search
catches instantly (see the "Eliquis" test that motivated this).

RRF is the fusion method: instead of trying to compare dense COSINE
scores against BM25 scores directly (different scales, not comparable),
it only looks at each method's RANKING (1st place, 2nd place, ...) and
combines those. A chunk ranked highly by EITHER method gets a high
combined score; this is a standard, simple, effective fusion technique.
"""

# Cache of built BM25 indexes, keyed by Qdrant collection name -- built
# once per collection, reused across searches (rebuilding on every query
# would be wasteful).
_bm25_cache = {}


def _tokenize(text: str) -> list:
    return text.lower().split()


def _build_bm25_index(client, collection_name: str):
    """
    BM25 needs the WHOLE corpus in memory (unlike Qdrant's vector search,
    which is designed for large collections). We fetch every chunk from
    Qdrant once via scroll() (paginated fetch-all), build the index, and
    cache it -- collections here are small (a few hundred chunks), so
    this is cheap.
    """
    if collection_name in _bm25_cache:
        return _bm25_cache[collection_name]

    from rank_bm25 import BM25Okapi

    all_points = []
    offset = None
    while True:
        points, offset = client.scroll(collection_name=collection_name, limit=100, offset=offset, with_payload=True)
        all_points.extend(points)
        if offset is None:
            break

    texts = [p.payload["text"] for p in all_points]
    ids = [p.id for p in all_points]
    payloads = [p.payload for p in all_points]

    tokenized_corpus = [_tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    index = {"bm25": bm25, "ids": ids, "payloads": payloads}
    _bm25_cache[collection_name] = index
    return index


def bm25_ranked_ids(client, collection_name: str, query: str, top_k: int) -> list:
    """Returns a list of point IDs, best match first."""
    index = _build_bm25_index(client, collection_name)
    scores = index["bm25"].get_scores(_tokenize(query))

    ranked_positions = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
    return [index["ids"][i] for i in ranked_positions if scores[i] > 0]  # drop zero-score (irrelevant) matches


def reciprocal_rank_fusion(rankings: list, k: int = 60) -> list:
    """
    rankings: a list of ranked-ID-lists, one per retrieval method, each
    best-match-first. Returns a single fused list of IDs, best first.

    RRF formula per id: sum over every ranking it appears in of
    1 / (k + rank), where rank is 0-indexed position in that ranking.
    An id missing from a ranking contributes 0 for that method -- it's
    not penalized, just not boosted by that method.
    """
    scores = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.keys(), key=lambda item_id: -scores[item_id])
