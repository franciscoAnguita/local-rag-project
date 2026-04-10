
"""
generator.py — Local LLM answer generation.

Model: google/flan-t5-base
  • seq2seq (text-to-text) — actually follows instructions, unlike GPT-2
  • Runs on CPU, ~250 MB download on first use
  • No API key required

Why not GPT-2?
  GPT-2 is a pure text-completion model. It continues the prompt rather
  than answering the question, making it unsuitable for RAG Q&A.
  Flan-T5 was fine-tuned on instruction-following tasks and returns
  concise, grounded answers.
"""

from transformers import pipeline


class AnswerGenerator:

    def __init__(self, model_name: str = "google/flan-t5-base"):
        
        print(f"Loading LLM: {model_name}  (downloads weights on first run) ...")
        self.pipe = pipeline(
            "text2text-generation",
            model=model_name,
            max_new_tokens=256,
        )
        print("LLM ready.")

    def generate(self, query: str, context: str) -> str:

        """
        Build a grounded prompt and return the model's answer.
        The prompt is NOT included in the returned string.
        """

        prompt = (
            "Answer the question using only the information in the context below.\n"
            "Be concise and factual. If the answer is not in the context, say so.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )

        result = self.pipe(prompt)
        # text2text-generation returns only the generated text — no prompt stripping needed
        return result[0]["generated_text"].strip()