# 📚 Local RAG System

A fully local **Retrieval-Augmented Generation** pipeline that lets you upload any PDF and ask natural-language questions — no API keys, no data leaving your machine.

Built as part of the IBM AI Engineering certification path.

---

## Architecture

```
PDF
 └─▶ document_loader.py   extract & clean text
      └─▶ chunking.py      sentence-aware overlapping windows
           └─▶ embeddings.py   all-mpnet-base-v2 → dense vectors
                └─▶ embeddingCache.py   pickle cache (skips re-encoding)
                     └─▶ vector_store.py   FAISS flat L2 index

User question
 └─▶ embeddings.py         embed query
      └─▶ vector_store.py  retrieve top-5 chunks
           └─▶ reRank.py   cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
                └─▶ generator.py   flan-t5-base → grounded answer
```

---

## Features

- **Sentence-aware chunking** — NLTK splits on sentence boundaries; overlapping windows preserve cross-sentence context
- **High-quality embeddings** — `all-mpnet-base-v2` (768-dim) for richer semantic representation
- **FAISS vector search** — fast approximate nearest-neighbour retrieval
- **Cross-encoder reranking** — `ms-marco-MiniLM-L-6-v2` re-scores retrieved chunks for precision
- **Instruction-following LLM** — `flan-t5-base` (seq2seq, CPU-friendly) generates concise grounded answers
- **Embedding cache** — avoids re-encoding the same PDF on every reload
- **Streamlit UI** — drag-and-drop PDF upload, chat-style Q&A, expandable context viewer
- **CLI mode** — `python main.py your_doc.pdf` for terminal use

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/<you>/local-rag-project.git
cd local-rag-project

# 2. Virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4a. Streamlit UI  ← recommended
streamlit run app.py

# 4b. CLI
python main.py data/sample.pdf
```

Model weights download automatically on first run (~500 MB total).

---

## Project Structure

```
local-rag-project/
├── app.py               Streamlit UI
├── main.py              CLI entrypoint
├── rag_pipeline.py      Orchestrator — wires all modules together
├── document_loader.py   PDF → clean text
├── chunking.py          Text → overlapping sentence chunks (NLTK)
├── embeddings.py        Chunks/query → dense vectors (sentence-transformers)
├── embeddingCache.py    Pickle cache for document embeddings
├── vector_store.py      FAISS index — build, search, save, load
├── reRank.py            Cross-encoder reranker
├── generator.py         Local LLM answer generation (flan-t5-base)
├── requirements.txt
├── data/
│   └── sample.pdf       ← put your test PDF here
└── README.md
```

---

## Tech Stack

| Component | Library | Role |
|---|---|---|
| Text extraction | `pypdf` | PDF → raw text |
| Tokenisation | `nltk` | Sentence splitting |
| Embeddings | `sentence-transformers` | Semantic encoding |
| Vector DB | `faiss-cpu` | Fast similarity search |
| Reranker | `sentence-transformers` CrossEncoder | Precision retrieval |
| LLM | `transformers` flan-t5-base | Answer generation |
| UI | `streamlit` | Web interface |

---

## Design Notes

**Why flan-t5 instead of gpt2?**
GPT-2 is a text-completion model — it continues the prompt rather than answering the question. Flan-T5 was instruction-tuned for Q&A tasks and returns concise, grounded answers directly.

**Why reranking?**
Embedding similarity captures rough semantic overlap but can miss nuance. The cross-encoder scores query-chunk pairs jointly, catching relevance that bi-encoder embeddings miss — a standard production RAG pattern.

**Why sentence-level chunks?**
Character-based splits can break sentences mid-way, fragmenting meaning. Sentence-level windows with overlap preserve grammatical and semantic coherence.

---

*Francisco — IBM AI Engineering Certification Portfolio, 2025*
