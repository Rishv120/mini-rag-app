import logging, time
import httpx
from . import config as C

log = logging.getLogger("rag")
TIMEOUT = httpx.Timeout(60.0)

class ProviderError(Exception):
    pass

def _post(url, headers, payload, name):
    try:
        r = httpx.post(url, headers=headers, json=payload, timeout=TIMEOUT)
    except httpx.HTTPError as e:
        raise ProviderError(f"{name} unreachable: {e}") from e
    if r.status_code == 429:
        raise ProviderError(f"{name} rate limit hit (free tier). Retry shortly.")
    if r.status_code >= 400:
        raise ProviderError(f"{name} error {r.status_code}: {r.text[:200]}")
    return r.json()

def embed(texts: list[str], input_type: str) -> list[list[float]]:
    """input_type: 'search_document' for indexing, 'search_query' for queries."""
    out = []
    for i in range(0, len(texts), 96):  # Cohere batch limit
        data = _post(
            "https://api.cohere.com/v2/embed",
            {"Authorization": f"Bearer {C.COHERE_API_KEY}"},
            {"model": C.EMBED_MODEL, "texts": texts[i : i + 96],
             "input_type": input_type, "embedding_types": ["float"]},
            "Cohere embed",
        )
        out.extend(data["embeddings"]["float"])
    return out

def rerank(query: str, docs: list[str], top_n: int) -> list[tuple[int, float]]:
    data = _post(
        "https://api.cohere.com/v2/rerank",
        {"Authorization": f"Bearer {C.COHERE_API_KEY}"},
        {"model": C.RERANK_MODEL, "query": query, "documents": docs, "top_n": top_n},
        "Cohere rerank",
    )
    return [(r["index"], r["relevance_score"]) for r in data["results"]]

SYSTEM = (
    "You answer strictly from the numbered context snippets. Cite every claim "
    "inline like [1] or [2] using the snippet numbers. If the snippets do not "
    "contain the answer, reply exactly: NO_ANSWER. Never use outside knowledge."
)

def generate(query: str, snippets: list[str]) -> tuple[str, dict]:
    ctx = "\n\n".join(f"[{i+1}] {s}" for i, s in enumerate(snippets))
    data = _post(
        "https://api.groq.com/openai/v1/chat/completions",
        {"Authorization": f"Bearer {C.GROQ_API_KEY}"},
        {"model": C.GROQ_MODEL, "temperature": 0.1,
         "messages": [{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {query}"}]},
        "Groq",
    )
    return data["choices"][0]["message"]["content"].strip(), data.get("usage", {})
