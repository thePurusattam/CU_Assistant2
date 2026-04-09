from sentence_transformers import CrossEncoder

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


def rerank(query: str, chunks: list, top_k: int = 5) -> list:
    """
    Re-rank a list of chunk dicts using a CrossEncoder model.

    Each dict must have a "text" key.  The function attaches a
    "rerank_score" (float, higher = more relevant) to each dict and
    returns the top_k highest-scoring ones.
    """
    if not chunks:
        return chunks

    model = get_reranker()
    passages = [c.get("text", "") for c in chunks]
    pairs = [(query, p) for p in passages]
    scores = model.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)

    ranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]
