"""
document_loader.py — Load a PDF and return clean plain text.
"""

import re
from pypdf import PdfReader


def clean_text(text: str) -> str:
    """Fix common PDF extraction artefacts."""
    text = re.sub(r"-\n", "", text)    # rejoin hyphenated line-breaks
    text = re.sub(r"\n+", " ", text)   # collapse newlines to spaces
    text = re.sub(r"\s+", " ", text)   # collapse multiple spaces
    return text.strip()


def load_pdf(file_path: str) -> str:
    """
    Extract and clean text from every page of a PDF.
    """

    reader = PdfReader(file_path)
    raw = ""
    
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            raw += page_text          # accumulate first …

    return clean_text(raw)            # … then clean once


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/sample.pdf"
    print(load_pdf(path)[:500])