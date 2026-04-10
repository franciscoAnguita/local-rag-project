
"""
main.py — CLI entrypoint for the Local RAG System

Usage:
    python main.py                        # uses data/sample.pdf
    python main.py path/to/your/doc.pdf   # uses a custom PDF
"""

import sys
from rag_pipeline import RAGPipeline


if __name__ == "__main__":
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample.pdf"

    rag = RAGPipeline(file_path=pdf_path)

    print("Ask questions about your document (type 'quit' to exit)\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if question.lower() in ("quit", "exit", "q", ""):
            break

        answer, context = rag.ask(question)

        print("\n--- CONTEXT (post-reranking) ---")
        print(context)
        print("\n=== ANSWER ===")
        print(answer)
        print()