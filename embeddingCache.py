
"""
embeddingCache.py — Pickle-based cache for document embeddings.

Avoids re-encoding the same PDF on every Streamlit reload.
Cache is invalidated automatically when a new PDF is processed.
"""

import os
import pickle
import numpy as np


class EmbeddingCache:

    def __init__(self, path: str = "embeddings.pkl"):
        self.path = path


    def save(self, embeddings: np.ndarray) -> None:
        with open(self.path, "wb") as f:
            pickle.dump(embeddings, f)
        print(f"💾 Embeddings cached → {self.path}")


    def load(self) -> np.ndarray | None:
        if os.path.exists(self.path):
            with open(self.path, "rb") as f:
                print(f"📂 Embeddings loaded from cache ← {self.path}")
                return pickle.load(f)
        return None
    

    def invalidate(self) -> None:
        # Delete the cache file (call when a new PDF is uploaded).
        if os.path.exists(self.path):
            os.remove(self.path)