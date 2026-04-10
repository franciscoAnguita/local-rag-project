
"""
vector_store.py — FAISS-backed nearest-neighbour retrieval.
"""

import numpy as np
import faiss


class VectorStore:

    def __init__(self, embeddings: np.ndarray):
        """Build a flat L2 index from a pre-computed embedding matrix."""
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings.astype(np.float32))

    def search(self, query_embedding: np.ndarray, k: int = 5) -> np.ndarray:
        """
        Return indices of the k most similar chunks.
        query_embedding must be shape (1, dim).
        """
        _, indices = self.index.search(query_embedding.astype(np.float32), k)
        return indices


    # ── Persistence ──────────────────────────────────────────────────────────
    def save(self, path: str = "faiss_index.bin"):
        faiss.write_index(self.index, path)
        print(f"Index saved → {path}")


    @classmethod
    def load(cls, path: str = "faiss_index.bin"):
        obj = cls.__new__(cls)
        obj.index     = faiss.read_index(path)
        obj.dimension = obj.index.d
        print(f"Index loaded ← {path}")
        return obj