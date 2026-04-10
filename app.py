
"""
app.py — Streamlit UI for the Local RAG System

Run with:
    streamlit run app.py
"""

import os
import tempfile
import streamlit as st


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Local RAG — Ask Your Documents",
    page_icon="📚",
    layout="centered",
)

st.title("📚 Local RAG — Ask Your Documents")
st.caption(
    "Upload a PDF → ask questions → get answers grounded in your document. "
    "Everything runs locally — no API keys, no data sent anywhere."
)

# ── Lazy import so Streamlit doesn't crash before the user uploads ────────────
# (avoids the "data/sample.pdf not found" crash on startup)


# ── Session state ─────────────────────────────────────────────────────────────
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "history" not in st.session_state:
    st.session_state.history  = []   # list of (question, answer, context)



# ── Sidebar — document upload ─────────────────────────────────────────────────
with st.sidebar:
    st.header("1 — Upload a document")
    uploaded_file = st.file_uploader("Choose a PDF", type="pdf")

    if uploaded_file and st.button("⚙️  Process document"):
        with st.spinner("Loading, chunking, embedding … (first run downloads model weights)"):
            # Write to a temporary file so pypdf/pipeline can read it
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            # Invalidate old embedding cache whenever a new PDF is loaded
            from embeddingCache import EmbeddingCache
            EmbeddingCache().invalidate()

            from rag_pipeline import RAGPipeline
            try:
                st.session_state.pipeline = RAGPipeline(file_path=tmp_path)
                st.session_state.history  = []
                st.success(f"✅ Ready — {len(st.session_state.pipeline.chunks)} chunks indexed.")
            except Exception as e:
                st.error(f"❌ Error: {e}")
            finally:
                os.unlink(tmp_path)

    if st.session_state.pipeline:
        st.info(f"📄 {len(st.session_state.pipeline.chunks)} chunks in memory")

    st.divider()
    st.header("About")
    st.markdown(
        "**Pipeline**\n"
        "- `pypdf` — text extraction\n"
        "- `nltk` — sentence chunking\n"
        "- `all-mpnet-base-v2` — embeddings\n"
        "- `FAISS` — vector search\n"
        "- `ms-marco-MiniLM` — reranking\n"
        "- `flan-t5-base` — answer generation\n\n"
        "_No data leaves your machine._"
    )



# ── Main panel — Q&A ──────────────────────────────────────────────────────────
st.header("2 — Ask a question")

if st.session_state.pipeline is None:
    st.info("👈 Upload and process a PDF to get started.")
else:
    query = st.text_input(
        "Your question",
        placeholder="e.g. What are the main arguments of this document?",
    )

    if st.button("🔍 Ask") and query.strip():
        with st.spinner("Retrieving, reranking, generating …"):
            try:
                answer, context = st.session_state.pipeline.ask(query)
                st.session_state.history.append((query, answer, context))
            except Exception as e:
                st.error(f"❌ Error during query: {e}")


    # ── Conversation history ──────────────────────────────────────────────────
    for q, a, ctx in reversed(st.session_state.history):
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.write(a)
            with st.expander("📎 Retrieved context (post-reranking)"):
                st.text(ctx)