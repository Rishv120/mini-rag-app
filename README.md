# Mini RAG APP

Paste or upload text, it is chunked, embedded and stored in a hosted vector DB. Questions are answered by an LLM using only retrieved passages, with inline `[n]` citations that map to source snippets.

**Live URL:** `<https://mini-rag-u3kl.onrender.com>`  
**Resume:** `<https://drive.google.com/drive/folders/1fHe3VMT_7bYVwzXNxP1xN3OSBWnxC5Yo>`  
**Author:** `<Rishabh ALok Vashishth>`

## Architecture

```mermaid
flowchart LR
  UI[Browser UI] -->|text / file| API[FastAPI]
  API --> CH[Chunker 1000 tok, 12% overlap]
  CH --> EMB[Cohere embed-english-v3.0]
  EMB --> Q[(Pinecone)]
  UI -->|question| API
  API --> QE[Embed query] --> Q
  Q -->|top 20| MMR[MMR lambda 0.6]
  MMR --> RR[Cohere rerank-english-v3.0 top 5]
  RR -->|score >= 0.15| LLM[Groq llama-3.3-70b]
  LLM -->|answer + citations| UI
```

## Providers

| Concern | Provider | Why |
|---|---|---|
| Vector DB | Pinecone serverless (free Starter) | hosted, metadata, cosine, namespaces |
| Embeddings | Cohere `embed-english-v3.0` (1024-d) | separate document/query input types |
| Reranker | Cohere `rerank-english-v3.0` | scores also drive no-answer gating |
| LLM | Groq `llama-3.3-70b-versatile` | fast free tier |
| Host | Render free (Docker) | health check at `/api/health` |

## Index config / schema

- Index: `mini-rag` (serverless, aws/us-east-1), 1024 dims, cosine, namespace `default`
- Metadata: `doc_id`, `title`, `source`, `section`, `position`, `text`
- Upsert: point id = UUIDv5(`doc_id:position`), `doc_id` = SHA-1 of text. Re-submitting the same text overwrites instead of duplicating.

## Chunking

Word-window approximation of tokens (words x 1.3). Default 1,000 tokens, 12% overlap. Section metadata is taken from the nearest preceding Markdown heading. Tunable via env vars `CHUNK_TOKENS`, `CHUNK_OVERLAP_PCT`.

## Retriever / reranker

1. Embed query (`search_query`), fetch top **20** by cosine.
2. **MMR** (lambda 0.6) reorders for relevance and diversity.
3. **Cohere Rerank** picks top **5**; anything below relevance **0.15** is dropped.
4. If nothing survives, or the LLM returns `NO_ANSWER`, the UI shows a clear "No answer found" state.

## Quick start

```bash
cp .env.example .env   # fill in 3 keys
pip install -r requirements.txt
set -a; source .env; set +a
uvicorn app.main:app --reload
pytest                  # unit tests (chunking, MMR)
python eval/run_eval.py http://localhost:8000   # gold-set eval
```

Deploy: push to GitHub, create a Render "Blueprint" from the repo (`render.yaml`), add the three secrets. API keys stay server-side.

## Evaluation

`eval/gold.json` holds 5 Q/A pairs over `eval/sample_doc.md` (4 answerable, 1 deliberately unanswerable). `eval/run_eval.py` reports success rate and retrieval hit-rate (a precision/recall proxy: does a returned source contain the expected facts).

**Result:** `<PASTE OUTPUT OF run_eval.py HERE, e.g. Success 5/5, Retrieval hit-rate 4/4>`

## Remarks

- Pinecone is eventually consistent: a query run within a second or two of indexing may miss the newest chunks.
- Cohere trial keys are rate limited (~100 calls/min); the app returns a readable 502 message when a provider limit is hit.
- Render free instances sleep after inactivity; first request can take ~30-50 s.
- Token counts are approximate (word-based); real usage and a rough cost come from Groq's response.
- Only UTF-8 text/Markdown uploads (PDF parsing is a next step).
- No auth and a shared collection: anyone can index text. Next: per-session namespaces, rate limiting, PDF/HTML loaders, hybrid (BM25 + dense) search, streaming answers, larger gold set with automatic faithfulness scoring (Ragas).
- Built with FastAPI, the Pinecone SDK and httpx; no RAG framework or copied template.
