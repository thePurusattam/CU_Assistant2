import os
import pickle
import sys
import numpy as np
import faiss

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.pdf_loader import extract_text_from_pdf
from modules.embedder import build_embeddings, clear_index, _get_model, META_PATH, INDEX_PATH

PDF_DIR = os.path.join("data", "pdfs")


def reindex_all():
    """Clear the index and rebuild it from every PDF in data/pdfs/."""
    print("Clearing existing index...")
    clear_index()

    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print("No PDFs found in data/pdfs/")
        return

    for filename in pdf_files:
        path = os.path.join(PDF_DIR, filename)
        print(f"Indexing {filename}...")
        pages = extract_text_from_pdf(path)
        count = build_embeddings(pages, source_name=filename)
        print(f"  {count} chunks added.")

    print("All PDFs re-indexed successfully.")


def index_single_pdf(pdf_path: str) -> int:
    """
    Index one PDF, appending its chunks to the existing index.
    Returns the number of chunks added.
    Skips if the source is already indexed (call delete_pdf_from_index first to replace).
    """
    source_name = os.path.basename(pdf_path)
    existing = [s for s, _ in list_indexed_sources()]
    if source_name in existing:
        return 0   # caller should check and warn

    pages = extract_text_from_pdf(pdf_path)
    return build_embeddings(pages, source_name=source_name)


def delete_pdf_from_index(source_name: str):
    """
    Remove all chunks for source_name and rebuild the FAISS index from scratch.
    (IndexFlatL2 does not support in-place deletion.)
    """
    if not os.path.exists(META_PATH):
        return

    with open(META_PATH, "rb") as f:
        metadata = pickle.load(f)

    remaining = [m for m in metadata if m.get("source") != source_name]
    if not remaining:
        clear_index()
        return

    model = _get_model()
    texts = [m["text"] for m in remaining]
    embeddings = model.encode(texts, show_progress_bar=False)

    new_index = faiss.IndexFlatL2(embeddings.shape[1])
    new_index.add(np.array(embeddings).astype("float32"))

    for i, m in enumerate(remaining):
        m["id"] = i

    faiss.write_index(new_index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(remaining, f)


def list_indexed_sources() -> list:
    """
    Return list of (source_name, chunk_count) tuples for every indexed PDF.
    """
    if not os.path.exists(META_PATH):
        return []
    with open(META_PATH, "rb") as f:
        metadata = pickle.load(f)
    counts = {}
    for m in metadata:
        src = m.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    return sorted(counts.items())


if __name__ == "__main__":
    reindex_all()
