"""Export the passage vectors for the public deployment (no document text): deploy/vectors/.

    python scripts/build_index.py
    python scripts/export_vectors.py

See src/medibot/deploy.py for how the server rebuilds the knowledge base from them.
"""

from __future__ import annotations

from medibot.config import get_settings
from medibot.deploy import VECTORS_DIR, export_vectors

if __name__ == "__main__":
    data = export_vectors(get_settings())
    print(f"{data['count']} passage vectors and {len(data['files'])} file hashes written to {VECTORS_DIR}")
