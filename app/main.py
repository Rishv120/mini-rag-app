import hashlib, logging, time
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import config as C, providers as P, store as S
from .chunking import chunk_text, approx_tokens
from .mmr import mmr

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("rag")
app = FastAPI(title="Mini RAG")
MAX_CHARS = 400_000

@app.exception_handler(P.ProviderError)
async def provider_err(_, e: P.ProviderError):
    log.warning("provider error: %s", e)
    return JSONResponse({"error": str(e)}, status_code=502)

class IngestIn(BaseModel):
    text: str = Field(min_length=20, max_length=MAX_CHARS)
    title: str = Field(default="Pasted text", max_length=200)

class QueryIn(BaseModel):
    query: str = Field(min_length=3, max_length=1000)

def _ingest(text: str, title: str, source: str):
    t0 = time.perf_counter()
    doc_id = hashlib.sha1(text.encode()).hexdigest()[:16]
    chunks = chunk_text(text, C.CHUNK_TOKENS, C.CHUNK_OVERLAP_PCT)
    vecs = P.embed([c.text for c in chunks], "search_document")
    S.upsert(doc_id, title, source, chunks, vecs)
    ms = round((time.perf_counter() - t0) * 1000)
    log.info("ingested doc=%s chunks=%d ms=%d", doc_id, len(chunks), ms)
    return {"doc_id": doc_id, "chunks": len(chunks), "embed_tokens_est": sum(approx_tokens(c.text) for c in chunks), "ms": ms}

@app.post("/api/ingest")
def ingest(body: IngestIn):
    return _ingest(body.text, body.title, "pasted")

@app.post("/api/upload")
async def upload(file: UploadFile = File(...), title: str = Form("")):
    raw = await file.read()
    if len(raw) > 2_000_000:
        raise HTTPException(413, "File too large (max 2 MB).")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(415, "Only UTF-8 text/markdown files are supported.")
    if len(text.strip()) < 20:
        raise HTTPException(422, "File has too little text.")
    return _ingest(text[:MAX_CHARS], title or file.filename, file.filename or "upload")

@app.post("/api/query")
def query(body: QueryIn):
    timings = {}
    t = time.perf_counter()
    qv = P.embed([body.query], "search_query")[0]
    timings["embed_ms"] = round((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    hits = S.search(qv, C.RETRIEVE_K)
    if not hits:
        return {"answer": None, "no_answer": True, "reason": "The index is empty. Add some text first.", "sources": [], "timings": timings}
    keep = mmr(qv, [h.vector for h in hits], min(len(hits), C.RETRIEVE_K), C.MMR_LAMBDA)
    cands = [hits[i] for i in keep]
    timings["retrieve_ms"] = round((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    ranked = P.rerank(body.query, [c.payload["text"] for c in cands], C.RERANK_TOP_N)
    timings["rerank_ms"] = round((time.perf_counter() - t) * 1000)
    ranked = [(i, s) for i, s in ranked if s >= C.MIN_RELEVANCE]
    if not ranked:
        return {"answer": None, "no_answer": True, "reason": "Nothing in the index was relevant enough to answer.", "sources": [], "timings": timings}

    sources = [{"n": n + 1, "score": round(s, 3), "text": cands[i].payload["text"],
                "title": cands[i].payload["title"], "source": cands[i].payload["source"],
                "section": cands[i].payload["section"], "position": cands[i].payload["position"]}
               for n, (i, s) in enumerate(ranked)]

    t = time.perf_counter()
    answer, usage = P.generate(body.query, [s["text"] for s in sources])
    timings["llm_ms"] = round((time.perf_counter() - t) * 1000)
    timings["total_ms"] = sum(timings.values())
    log.info("query ok timings=%s usage=%s", timings, usage)

    no_answer = answer.strip().startswith("NO_ANSWER")
    pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    return {"answer": None if no_answer else answer, "no_answer": no_answer,
            "reason": "The retrieved passages don't contain the answer." if no_answer else None,
            "sources": [] if no_answer else sources, "timings": timings,
            "tokens": {"prompt": pt, "completion": ct},
            # rough: Groq llama-3.3-70b list price ~ $0.59/M in, $0.79/M out
            "cost_usd_est": round(pt * 0.59e-6 + ct * 0.79e-6, 6)}

@app.get("/api/health")
def health():
    try:
        return {"ok": True, "chunks_indexed": S.count()}
    except Exception as e:
        log.exception("health failed")
        return JSONResponse({"ok": False, "error": str(e)}, status_code=503)

app.mount("/static", StaticFiles(directory=Path(__file__).parent.parent / "static"), name="static")

@app.get("/")
def index():
    return FileResponse(Path(__file__).parent.parent / "static" / "index.html")
