import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

EMB_DIR    = os.path.join("data", "embeddings")
INDEX_PATH = os.path.join(EMB_DIR, "vector.index")
META_PATH  = os.path.join(EMB_DIR, "metadata.pkl")

os.makedirs(EMB_DIR, exist_ok=True)

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def build_embeddings(pages: list, source_name: str) -> int:
    """
    Build and persist FAISS embeddings for one document.

    Parameters
    ----------
    pages       : list[tuple[str, int]]  — (page_text, page_number) from pdf_loader
    source_name : str                    — filename used as the citation source label

    Returns
    -------
    int — number of chunks added
    """
    model = _get_model()

    # Flatten pages into line-level chunks, preserving page number
    chunks = []
    for page_text, page_num in pages:
        for line in page_text.splitlines():   # one chunk per line (preserves table rows)
            line = line.strip()
            if len(line) > 8:                # skip noise / very short fragments
                chunks.append((line, page_num))

    if not chunks:
        return 0

    texts      = [c[0] for c in chunks]
    page_nums  = [c[1] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False)

    # Load existing index / metadata or create new ones
    if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
        index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, "rb") as f:
            metadata = pickle.load(f)
    else:
        index    = faiss.IndexFlatL2(embeddings.shape[1])
        metadata = []

    start_id = len(metadata)
    index.add(np.array(embeddings).astype("float32"))

    for i, (text, page_num) in enumerate(zip(texts, page_nums)):
        metadata.append({
            "id":     start_id + i,
            "text":   text,
            "source": source_name,
            "page":   page_num,
        })

    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)

    return len(chunks)


def clear_index():
    """Delete the FAISS index and metadata so reindex_all starts fresh."""
    for path in (INDEX_PATH, META_PATH):
        if os.path.exists(path):
            os.remove(path)


def load_embeddings():
    """Load the FAISS index and metadata list."""
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError("No FAISS index found. Please re-index first.")
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata
