
"""
embeddings.py — Sentence-transformer embedding model.

Model: all-mpnet-base-v2  (768-dim, higher quality than MiniLM)
Falls back gracefully; swap model_name for a lighter model if RAM is tight.
"""


import numpy as np
from sentence_transformers import SentenceTransformer



class EmbeddingModel:

    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        print(f"Loading embedding model: {model_name} ...")
        self.model = SentenceTransformer(model_name)
        

    def encode(self, texts: list[str]) -> np.ndarray:
        """
        Encode a list of strings and return a 2-D float32 NumPy array.
        Works for both document chunks and single-element query lists.
        """
        return self.model.encode(
            texts,
            show_progress_bar=len(texts) > 20,
            convert_to_numpy=True,
        ).astype(np.float32)