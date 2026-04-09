import fitz  # PyMuPDF


def extract_text_from_pdf(pdf_path: str) -> list:
    """
    Extract text from each page of a PDF.

    Returns
    -------
    list[tuple[str, int]]  — (page_text, 1-based page_number) for every page
    """
    pages = []
    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            raw = page.get_text("text")
            # Normalise each line individually — preserves line breaks for chunking
            lines = [" ".join(ln.split()) for ln in raw.splitlines()]
            clean = "\n".join(ln for ln in lines if ln)
            if clean:
                pages.append((clean, page_num))
    return pages
