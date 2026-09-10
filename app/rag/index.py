"""
Run: python -m app.rag.index

Indexes every .md file in data/medical_prep_docs/ into the Qdrant
collection named in domains.py's kb_collection for medical_prep.

NOTE on the embedding model: this uses sentence-transformers
(all-MiniLM-L6-v2), which downloads its weights from Hugging Face the
first time it runs. That download could not be tested in the sandbox
this was built in (network there is locked to a small allowlist that
doesn't include Hugging Face) -- so this is the one piece you're
verifying for real on your machine, not something already proven to
work end-to-end. The Qdrant indexing/search calls themselves WERE
tested for real, against Qdrant's in-memory mode, using a stand-in
embedder -- see chunking.py's test for that verification.
"""

import glob
import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

from app.agent.domains import get_domain_config
from app.rag.chunking import chunk_document

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, 384-dim, good default
EMBEDDING_DIM = 384


def get_qdrant_client() -> QdrantClient:
    # Points at this project's OWN dedicated Qdrant container (see
    # app/rag/config.py) -- not the default port, to avoid colliding
    # with guarded-agentic-rag's separate Qdrant instance.
    from app.rag.config import QDRANT_HOST, QDRANT_PORT
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def index_domain(domain_name: str, docs_folder: str):
    domain_config = get_domain_config(domain_name)
    collection_name = domain_config["kb_collection"]

    print(f"Loading embedding model '{EMBEDDING_MODEL_NAME}' (downloads on first run)...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    client = get_qdrant_client()

    # Create the collection fresh each time we index -- simplest correct
    # behavior for a project at this stage. (collection_exists + delete +
    # create, rather than the deprecated recreate_collection shortcut.)
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )

    points = []
    point_id = 0
    for filepath in sorted(glob.glob(os.path.join(docs_folder, "*.md"))):
        filename = os.path.basename(filepath)
        if filename == "README.md":
            continue  # that's the disclaimer file, not real content

        with open(filepath) as f:
            text = f.read()

        chunks = chunk_document(text)
        print(f"  {filename}: {len(chunks)} chunks")

        embeddings = model.encode(chunks)  # one embedding vector per chunk

        for chunk_text, embedding in zip(chunks, embeddings):
            points.append(
                PointStruct(
                    id=point_id,
                    vector=embedding.tolist(),
                    payload={"text": chunk_text, "source_file": filename},
                )
            )
            point_id += 1

    client.upsert(collection_name=collection_name, points=points)
    print(f"\nIndexed {len(points)} chunks into Qdrant collection '{collection_name}'.")


if __name__ == "__main__":
    index_domain("medical_prep", "data/medical_prep_docs")