
"""
rag_pipeline.py — Orchestrates the full RAG pipeline.

Flow:
  PDF → load → chunk → embed (cached) → FAISS index
  Query → embed → retrieve (k=5) → rerank → top-3 → LLM → answer
"""

import os
from document_loader import load_pdf
from chunking       import TextChunker
from embeddings     import EmbeddingModel
from vector_store   import VectorStore
from generator      import AnswerGenerator
from reRank         import Reranker
from embeddingCache import EmbeddingCache


class RAGPipeline:

    def __init__(self, file_path: str = "data/sample.pdf"):

        # ── Guard: tell the user clearly if the PDF is missing ───────────────
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"PDF not found: '{file_path}'\n"
                "Place your PDF at that path, or pass a different file_path."
            )

        print(f"Initializing RAG pipeline for: {file_path}")


        # 1. Load & clean PDF text
        text = load_pdf(file_path)


        # 2. Sentence-based chunking
        chunker    = TextChunker(chunk_size=5, overlap=2)
        self.chunks = chunker.chunk_text(text)
        print(f"   → {len(self.chunks)} chunks")


        # 3. Embeddings (with disk cache to speed up reloads)
        self.embedder = EmbeddingModel()
        cache         = EmbeddingCache()
        embeddings    = cache.load()

        if embeddings is None:
            print("   → Computing embeddings (first run)...")
            embeddings = self.embedder.encode(self.chunks)
            cache.save(embeddings)
        else:
            print("   → Embeddings loaded from cache.")


        # 4. FAISS vector store
        self.store = VectorStore(embeddings)


        # 5. Reranker + LLM generator
        self.reranker  = Reranker()
        self.generator = AnswerGenerator()

        print("✅ Pipeline ready.\n")

    # ── Query ────────────────────────────────────────────────────────────────
    def ask(self, query: str, retrieve_k: int = 5, use_top_n: int = 3) -> tuple[str, str]:
        """
        Run the full RAG query pipeline.

        Returns:
            (answer, context_used)
        """
        
        # Embed query
        query_embedding = self.embedder.encode([query])   # shape (1, dim)

        # Retrieve top-k chunks via FAISS
        indices          = self.store.search(query_embedding, k=retrieve_k)
        retrieved_chunks = [self.chunks[i] for i in indices[0]]

        # Rerank and keep top-n
        ranked_chunks = self.reranker.rerank(query, retrieved_chunks)
        top_chunks    = ranked_chunks[:use_top_n]

        # Build context (cap at 2000 chars to stay inside LLM context window)
        context = "\n\n---\n\n".join(top_chunks)[:2000]

        # Generate answer
        answer = self.generator.generate(query, context)

        return answer, context