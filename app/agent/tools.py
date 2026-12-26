"""
Tools are just Python functions the agent can choose to invoke. Later
(Step 3) search_knowledge_base will actually query Qdrant. For now it's a
stub so we can prove the *control flow* — agent decides to call a tool,
tool runs, result goes back to the agent — before we add real retrieval.

Keeping tools as plain functions (not classes) matches how LangGraph/most
agent frameworks expect them: name in, string out.
"""


from app.agent.domains import get_domain_config

# Loaded lazily (only when first needed) so importing this file doesn't
# require sentence-transformers/qdrant-client unless a real search
# actually happens -- keeps Step 1/2 tests fast and dependency-light.
_embedding_model = None
_qdrant_client = None


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def _get_qdrant_client():
    global _qdrant_client
    if _qdrant_client is None:
        from qdrant_client import QdrantClient
        from app.rag.config import QDRANT_HOST, QDRANT_PORT
        _qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    return _qdrant_client


# Which source file(s) a query is about. A question that names a procedure must
# only retrieve from that procedure's own document -- otherwise a word like
# "anesthesia" pulls in the surgery document and the answer mixes the two.
# Plain "anesthesia" / "fasting" are deliberately NOT here: they appear in
# several documents. Add a row when you add a document.
PROCEDURE_FILES = (
    (r"colonoscop\w*|sigmoidoscop\w*", "colonoscopy.md"),
    (r"\bmri\b|magnetic resonance", "mri_with_contrast.md"),
    (r"\bct\b|cat scan|computed tomography", "ct_with_contrast.md"),
    (r"blood ?work|blood test\w*|lab test\w*", "fasting_blood_work.md"),
    (r"surger\w*|outpatient", "outpatient_surgery_general_anesthesia.md"),
)


def detect_source_files(text: str) -> list:
    import re
    return [f for pattern, f in PROCEDURE_FILES if re.search(pattern, text, re.I)]


_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


def _apply_subsection_rule(query, ids, points_by_id):
    """
    Chunks under a "For a X:" sub-heading (e.g. "For a virtual colonoscopy")
    are kept only if the query contains all words of X; when several match,
    only the most specific (most words) survives. Chunks without a sub-heading
    are untouched. If nothing matches, or the rule would leave nothing, do nothing.
    """
    import re
    q_tokens = re.findall(r"[a-z]+", query.lower())

    def matched_words(sub):
        words = re.findall(r"[a-z]+", sub.lower())
        ok = words and all(any(t.startswith(w[:6]) for t in q_tokens) for w in words)
        return len(words) if ok else -1

    scored = {}
    for pid in ids:
        if pid not in points_by_id:
            continue
        m = re.search(r"\|\s*For (?:a|an) ([^:|]+?):", points_by_id[pid].payload["text"])
        scored[pid] = matched_words(m.group(1)) if m else None
    best = max((v for v in scored.values() if v is not None and v >= 0), default=None)
    if best is None:
        return ids
    kept = [pid for pid in ids if pid in scored and (scored[pid] is None or scored[pid] == best)]
    return kept or ids


def _select_top(query, ids, points_by_id, top_k):
    ids = _apply_subsection_rule(query, ids, points_by_id)
    ids = [pid for pid in ids if pid in points_by_id]
    if len(ids) <= 1:
        return ids[:top_k]
    try:
        scores = _get_reranker().predict([(query, points_by_id[pid].payload["text"]) for pid in ids])
    except Exception as e:
        print(f"[RERANK] unavailable, using fused order: {e!r}", flush=True)
        return ids[:top_k]
    order = sorted(range(len(ids)), key=lambda i: -float(scores[i]))
    return [ids[i] for i in order][:top_k]


def search_knowledge_base(query: str, domain: str, top_k: int = 3, source_files=None) -> str:
    """
    Real HYBRID retrieval: dense (semantic) search + BM25 (exact keyword)
    search, fused via Reciprocal Rank Fusion. Dense alone can miss exact
    rare terms (drug names, codes) that BM25 catches directly -- see the
    "Eliquis" test that motivated adding this.
    """
    from app.rag.hybrid import bm25_ranked_ids, reciprocal_rank_fusion
    if source_files is None:
        source_files = detect_source_files(query)

    domain_config = get_domain_config(domain)
    collection_name = domain_config["kb_collection"]

    model = _get_embedding_model()
    client = _get_qdrant_client()

    # Pull a WIDER candidate pool from each method than we actually want
    # to return -- fusion needs room to work with, and a chunk that's
    # (say) 7th for one method but 1st for the other should still win.
    candidate_pool_size = max(top_k * 10, 30)

    query_vector = model.encode(query).tolist()
    query_filter = None
    if source_files:
        from qdrant_client.models import Filter, FieldCondition, MatchAny
        query_filter = Filter(must=[FieldCondition(key="source_file", match=MatchAny(any=list(source_files)))])
    dense_results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=query_filter,
        limit=candidate_pool_size,
    ).points
    dense_ids = [r.id for r in dense_results]

    if source_files:
        wide = bm25_ranked_ids(client, collection_name, query, top_k=candidate_pool_size * 6)
        keep = set()
        if wide:
            keep = {pt.id for pt in client.retrieve(collection_name=collection_name, ids=wide,
                                                    with_payload=["source_file"], with_vectors=False)
                    if pt.payload.get("source_file") in source_files}
        bm25_ids = [i for i in wide if i in keep][:candidate_pool_size]
    else:
        bm25_ids = bm25_ranked_ids(client, collection_name, query, top_k=candidate_pool_size)

    fused_ids = reciprocal_rank_fusion([dense_ids, bm25_ids])[:candidate_pool_size]

    if not fused_ids:
        return f"No results found in '{collection_name}' for: '{query}'"

    # Fetch the actual text for the final fused ids, by point ID --
    # works regardless of whether a given id came from dense, BM25, or both.
    points = client.retrieve(collection_name=collection_name, ids=fused_ids)
    points_by_id = {p.id: p for p in points}
    fused_ids = _select_top(query, fused_ids, points_by_id, top_k)

    formatted = "\n\n".join(
        f"[source: {points_by_id[pid].payload['source_file']}]\n{points_by_id[pid].payload['text']}"
        for pid in fused_ids
        if pid in points_by_id
    )
    return formatted


def check_availability(procedure: str, domain: str) -> str:
    """Real tool -- checks the mock calendar store for open slots."""
    from app.scheduling.calendar_store import get_available_slots

    slots = get_available_slots(procedure)
    if not slots:
        return f"No available slots found for '{procedure}'."

    formatted_slots = "\n".join(f"- {s.isoformat()}" for s in slots)
    return f"Available slots for '{procedure}':\n{formatted_slots}"


def book_appointment(procedure: str, slot: str, domain: str) -> str:
    """Real tool -- actually books a slot, with real side effects (state change)."""
    from app.scheduling.calendar_store import book_slot

    result = book_slot(procedure, slot)
    if not result["success"]:
        return f"Could not book slot '{slot}' for '{procedure}' -- it may no longer be available. Suggest calling check_availability again."

    booking = result["booking"]
    return (
        f"Booked successfully. Confirmation ID: {booking['confirmation_id']}. "
        f"Procedure: {booking['procedure']}. Time: {booking['slot'].isoformat()}."
    )


# A registry so the graph can look up a tool by name at runtime.
TOOL_REGISTRY = {
    "search_knowledge_base": search_knowledge_base,
    "check_availability": check_availability,
    "book_appointment": book_appointment,
}