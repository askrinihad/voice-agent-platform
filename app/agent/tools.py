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
    Real hybrid... well, real DENSE retrieval for now (hybrid/reranking
    is a later enhancement). Embeds the query, searches the domain's
    Qdrant collection, returns the top_k matching chunks formatted as
    one string for the model to read.
    """
    domain_config = get_domain_config(domain)
    collection_name = domain_config["kb_collection"]

    model = _get_embedding_model()
    client = _get_qdrant_client()

    query_vector = model.encode(query).tolist()
    results = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
    ).points

    if not results:
        return f"No results found in '{collection_name}' for: '{query}'"

    formatted = "\n\n".join(
        f"[source: {r.payload['source_file']}, relevance: {r.score:.2f}]\n{r.payload['text']}"
        for r in results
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