import math

def _cos(a, b):
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0

def mmr(query_vec, cand_vecs, k: int, lam: float = 0.6) -> list[int]:
    """Maximal Marginal Relevance: returns indices of k candidates balancing
    relevance to the query against redundancy with already-picked items."""
    rel = [_cos(query_vec, v) for v in cand_vecs]
    chosen, remaining = [], list(range(len(cand_vecs)))
    while remaining and len(chosen) < k:
        def score(i):
            red = max((_cos(cand_vecs[i], cand_vecs[j]) for j in chosen), default=0.0)
            return lam * rel[i] - (1 - lam) * red
        best = max(remaining, key=score)
        chosen.append(best); remaining.remove(best)
    return chosen
