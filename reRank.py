
"""
reRank.py — Cross-encoder reranker for retrieved chunks.

Uses a lightweight MiniLM cross-encoder that scores (query, chunk) pairs
and returns chunks ordered by relevance — improving answer quality
beyond what cosine similarity alone provides.
"""

from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        print(f"Loading reranker: {model_name} ...")
        self.model = CrossEncoder(model_name)
        

    def rerank(self, query: str, chunks: list[str]) -> list[str]:
        """
        Score every (query, chunk) pair and return chunks sorted
        by relevance score descending.
        """
        if not chunks:
            return chunks

        pairs  = [(query, chunk) for chunk in chunks]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        return [chunk for chunk, _ in ranked]