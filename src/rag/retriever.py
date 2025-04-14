"""Retrieval helpers that wrap the ChromaDB similarity search."""

from src.embeddings.vectorstore import similarity_search


def retrieve(query: str, n_results: int = 6) -> list[dict]:
    """Return the most relevant chunks for the query."""
    return similarity_search(query, n_results=n_results)


def retrieve_for_player(query: str, player_name: str, n_results: int = 8) -> list[dict]:
    """Bias retrieval towards a specific player while keeping broader context."""
    # Player-specific chunks
    player_chunks = similarity_search(
        query,
        n_results=n_results // 2,
        where={"player_name": player_name},
    )
    # General chunks (may include the player anyway)
    general_chunks = similarity_search(query, n_results=n_results // 2)

    # Merge, deduplicating by text
    seen: set[str] = set()
    merged = []
    for chunk in player_chunks + general_chunks:
        if chunk["text"] not in seen:
            seen.add(chunk["text"])
            merged.append(chunk)
    return merged


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a single context string for the LLM."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        source_label = _source_label(meta)
        parts.append(f"[Source {i}: {source_label}]\n{chunk['text'].strip()}")
    return "\n\n---\n\n".join(parts)


def _source_label(meta: dict) -> str:
    chunk_type = meta.get("chunk_type", "unknown")
    if chunk_type == "match_summary":
        return f"Match Summary — {meta.get('home_team')} vs {meta.get('away_team')} ({meta.get('date')})"
    if chunk_type == "tactical":
        return f"Tactical Analysis — {meta.get('home_team')} vs {meta.get('away_team')} ({meta.get('date')})"
    if chunk_type == "player_performance":
        return (
            f"Player Performance — {meta.get('player_name')} vs "
            f"{meta.get('home_team')} vs {meta.get('away_team')} ({meta.get('date')})"
        )
    if chunk_type == "season_profile":
        return f"Season Profile — {meta.get('player_name')} ({meta.get('team')})"
    return chunk_type
