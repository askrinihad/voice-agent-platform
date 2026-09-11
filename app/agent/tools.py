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


def search_knowledge_base(query: str, domain: str, top_k: int = 3) -> str:
    """
    Real HYBRID retrieval: dense (semantic) search + BM25 (exact keyword)
    search, fused via Reciprocal Rank Fusion. Dense alone can miss exact
    rare terms (drug names, codes) that BM25 catches directly -- see the
    "Eliquis" test that motivated adding this.
    """
    from app.rag.hybrid import bm25_ranked_ids, reciprocal_rank_fusion

    domain_config = get_domain_config(domain)
    collection_name = domain_config["kb_collection"]

    model = _get_embedding_model()
    client = _get_qdrant_client()

    # Pull a WIDER candidate pool from each method than we actually want
    # to return -- fusion needs room to work with, and a chunk that's
    # (say) 7th for one method but 1st for the other should still win.
    candidate_pool_size = max(top_k * 3, 10)

    query_vector = model.encode(query).tolist()
    dense_results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=candidate_pool_size,
    ).points
    dense_ids = [r.id for r in dense_results]

    bm25_ids = bm25_ranked_ids(client, collection_name, query, top_k=candidate_pool_size)

    fused_ids = reciprocal_rank_fusion([dense_ids, bm25_ids])[:top_k]

    if not fused_ids:
        return f"No results found in '{collection_name}' for: '{query}'"

    # Fetch the actual text for the final fused ids, by point ID --
    # works regardless of whether a given id came from dense, BM25, or both.
    points = client.retrieve(collection_name=collection_name, ids=fused_ids)
    points_by_id = {p.id: p for p in points}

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