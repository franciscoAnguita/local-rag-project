"""
chunking.py — Split text into sentence-based overlapping chunks.

Uses NLTK's sentence tokenizer. The required punkt_tab data is downloaded
automatically and silently on first run (needs internet once).
"""

import nltk

# Idempotent — safe to call every startup; skips if already present.
nltk.download("punkt_tab", quiet=True)
nltk.download("punkt",     quiet=True)   # fallback for older NLTK builds

from nltk.tokenize import sent_tokenize


class TextChunker:
    """
    Splits text into overlapping windows of sentences.

    Args:
        chunk_size : sentences per chunk  (default 5)
        overlap    : sentences shared between consecutive chunks (default 2)
    """

    def __init__(self, chunk_size: int = 5, overlap: int = 2):
        self.chunk_size = chunk_size
        self.overlap    = overlap

    def chunk_text(self, text: str) -> list[str]:
        sentences = sent_tokenize(text)

        if not sentences:
            return []

        chunks: list[str] = []
        start = 0
        while start < len(sentences):
            window = sentences[start : start + self.chunk_size]
            chunk  = " ".join(window).strip()
            if chunk:
                chunks.append(chunk)
            start += self.chunk_size - self.overlap

        return chunks