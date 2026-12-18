import time, uuid
from types import SimpleNamespace
from pinecone import Pinecone, ServerlessSpec
from . import config as C

_pc = None
_index = None

def _client() -> Pinecone:
    global _pc
    if _pc is None:
        _pc = Pinecone(api_key=C.PINECONE_API_KEY)
    return _pc

def index():
    """Get (and lazily create) the serverless index. Free plan: aws / us-east-1."""
    global _index
    if _index is None:
        pc = _client()
        if not pc.has_index(C.INDEX_NAME):
            pc.create_index(
                name=C.INDEX_NAME, dimension=C.EMBED_DIM, metric="cosine",
                spec=ServerlessSpec(cloud=C.PINECONE_CLOUD, region=C.PINECONE_REGION),
            )
        for _ in range(60):  # wait until ready (~up to 60 s)
            if pc.describe_index(C.INDEX_NAME).status["ready"]:
                break
            time.sleep(1)
        _index = pc.Index(host=pc.describe_index(C.INDEX_NAME).host)
    return _index

def upsert(doc_id: str, title: str, source: str, chunks, vectors):
    """Deterministic ids (UUIDv5 of doc_id:position) => re-uploading the same
    text overwrites instead of duplicating. Namespace separates this app's data."""
    items = [
        {
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{ch.position}")),
            "values": v,
            "metadata": {"doc_id": doc_id, "title": title, "source": source,
                         "section": ch.section, "position": ch.position, "text": ch.text},
        }
        for ch, v in zip(chunks, vectors)
    ]
    idx = index()
    for i in range(0, len(items), 100):
        idx.upsert(vectors=items[i : i + 100], namespace=C.NAMESPACE)

def search(vector, k: int):
    res = index().query(vector=vector, top_k=k, include_metadata=True,
                        include_values=True, namespace=C.NAMESPACE)
    return [SimpleNamespace(payload=m["metadata"], vector=m["values"], score=m["score"])
            for m in res["matches"]]

def count() -> int:
    stats = index().describe_index_stats()
    return stats.get("namespaces", {}).get(C.NAMESPACE, {}).get("vector_count", 0)
