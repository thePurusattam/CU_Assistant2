import os
import pickle
import faiss
from sentence_transformers import SentenceTransformer

from modules.algorithms import quick_sort, knapsack_filter, discover_related_topics
from modules.reranker import rerank

EMBED_DIR = os.path.join("data", "embeddings")
INDEX_PATH = os.path.join(EMBED_DIR, "vector.index")
META_PATH  = os.path.join(EMBED_DIR, "metadata.pkl")

# Cache model at module level — avoid reloading on every query
_embed_model = None


def _get_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embed_model


def retrieve_chunks(
    query: str,
    top_k_initial: int = 15,
    top_k_final: int = 5,
    token_budget: int = 1500,
) -> tuple:
    """
    Full RAG retrieval pipeline:
      1. Encode query   (Sentence Transformer — Deep Learning)
      2. FAISS search   (approximate nearest neighbour)
      3. QuickSort      (sort by L2 score, ascending — lower = more similar)
      4. CrossEncoder   (reranking — transformer-based reranker)
      5. Knapsack       (token-budget-aware context selection)
      6. BFS            (discover related source documents)

    Returns
    -------
    chunks : list[dict]  — final context chunks with keys:
        text, source, page, score (FAISS L2), rerank_score
    trace  : dict        — pipeline metadata for UI visualisation
    """
    if not os.path.exists(INDEX_PATH) or not os.path.exists(META_PATH):
        raise FileNotFoundError(
            "FAISS index not found. Please re-index your PDFs first."
        )

    # 1 — Encode query
    model = _get_model()
    q_emb = model.encode([query], convert_to_numpy=True).astype("float32")

    # 2 — FAISS search
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as f:
        metadata = pickle.load(f)   # list[{"id", "text", "source", ...}]

    k = min(top_k_initial, index.ntotal)
    distances, indices = index.search(q_emb, k)

    candidates = []
    for dist, idx in zip(distances[0], indices[0]):
        if 0 <= int(idx) < len(metadata):
            entry = dict(metadata[int(idx)])   # copy so we don't mutate the pickle
            entry["score"] = float(dist)        # FAISS L2 distance (lower = better)
            entry.setdefault("page", "N/A")     # backward compat with old index
            candidates.append(entry)

    faiss_hits = len(candidates)
    if not candidates:
        raise ValueError(
            "No matching chunks found in the index. "
            "Try re-indexing your PDFs in the PDF Library tab."
        )

    # 3 — QuickSort by FAISS score (ascending — lower L2 = more similar)
    sorted_candidates = quick_sort(candidates, key=lambda x: x["score"])

    # 4 — CrossEncoder reranking
    reranked = rerank(query, sorted_candidates, top_k=top_k_final)
    after_rerank = len(reranked)

    # 5 — Knapsack token-budget filter
    final_chunks = knapsack_filter(reranked, token_budget=token_budget)
    after_knapsack = len(final_chunks)

    # 6 — BFS topic discovery
    related_topics = list(discover_related_topics(final_chunks))

    trace = {
        "faiss_hits":       faiss_hits,
        "after_sort":       faiss_hits,         # same count, now ordered
        "after_rerank":     after_rerank,
        "after_knapsack":   after_knapsack,
        "related_topics":   related_topics,
        "query":            query,
    }

    return final_chunks, trace
