# --- Quick Sort for ranking retrieved chunks by a key function ---
def quick_sort(arr, key=lambda x: x):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    pivot_val = key(pivot)
    left   = [x for x in arr if key(x) < pivot_val]
    middle = [x for x in arr if key(x) == pivot_val]
    right  = [x for x in arr if key(x) > pivot_val]
    return quick_sort(left, key) + middle + quick_sort(right, key)


# --- 0/1 Knapsack heuristic: select chunks fitting within a token budget ---
def knapsack_filter(chunks, token_budget=1500):
    """
    Greedy 0/1 Knapsack: maximise context richness within a token budget.
    Token count is approximated as word count (proxy for LLM tokens).
    """
    if not chunks:
        return []
    selected = []
    used = 0
    for chunk in chunks:
        words = len(chunk.get("text", "").split())
        if used + words <= token_budget:
            selected.append(chunk)
            used += words
    # Always return at least the first chunk so we never pass an empty context
    return selected if selected else chunks[:1]


# --- BFS traversal (explore related source documents) ---
def bfs(graph, start):
    visited, queue = set(), [start]
    while queue:
        node = queue.pop(0)
        if node not in visited:
            visited.add(node)
            queue.extend(graph.get(node, []))
    return visited


# --- DFS traversal (deeper search into related documents) ---
def dfs(graph, start, visited=None):
    if visited is None:
        visited = set()
    visited.add(start)
    for neighbour in graph.get(start, []):
        if neighbour not in visited:
            dfs(graph, neighbour, visited)
    return visited


# --- Build a topic graph from a result set ---
def build_topic_graph(chunks):
    """
    Build an adjacency dict where source PDFs that co-appear in the result set
    are considered related (edges between them).
    """
    sources = [c.get("source", "") for c in chunks]
    unique = list(dict.fromkeys(sources))          # preserve order, deduplicate
    graph = {s: [] for s in unique}
    for i, s1 in enumerate(unique):
        for s2 in unique[i + 1:]:
            if s1 != s2:
                graph[s1].append(s2)
                graph[s2].append(s1)
    return graph


# --- Discover topics related to the primary source via BFS ---
def discover_related_topics(chunks):
    """Returns the set of source PDF names reachable from the top chunk's source."""
    if not chunks:
        return set()
    graph = build_topic_graph(chunks)
    start = chunks[0].get("source", "")
    return bfs(graph, start)
