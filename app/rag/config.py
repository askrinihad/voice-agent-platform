"""
Shared Qdrant connection settings -- imported by both index.py (writes
data in) and tools.py (reads data out), so there's exactly one place to
change if the port/host ever changes, instead of two files that could
silently drift out of sync.

Port 6433 (NOT the default 6333) is deliberate: this project runs its
own dedicated Qdrant container, separate from guarded-agentic-rag's
Qdrant instance (which uses the default 6333) -- see ARCHITECTURE.md.
"""

import os

# Defaults keep running on the host unchanged; Docker overrides them with env vars.
QDRANT_HOST = os.environ.get("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6433"))
