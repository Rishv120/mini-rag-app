# Mini RAG App

Paste or upload text and it is chunked, embedded and stored in a hosted vector DB. Questions are answered by an LLM using **only** the retrieved passages, with inline `[n]` citations that map to source snippets. If the documents don't contain the answer, the app says so instead of guessing.

- **Live URL:** [https://mini-rag-u3kl.onrender.com](https://mini-rag-u3kl.onrender.com)
  *(Render free tier sleeps when idle. The first request can take 30-50 s.)*
- **Resume:** [Google Drive](https://drive.google.com/drive/folders/1fHe3VMT_7bYVwzXNxP1xN3OSBWnxC5Yo)
- **Author:** Rishabh Alok Vashishth

## Architecture

```mermaid
flowchart LR
  subgraph Ingest
    UI1[Browser UI] -->|text / file| API1[FastAPI]
    API1 --> CH[Chunker: 1000 tok, 12% overlap]
    CH --> EMB[Cohere embed-english-v3.0]
    EMB --> PC[(Pinecone)]
  end
  subgraph Query
    UI2[Browser UI] -->|question| API2[FastAPI]
    API2 --> QE[Embed query] --> PC
    PC -->|top 20| MMR[MMR, lambda 0.6]
    MMR --> RR[Cohere rerank-english-v3.0, top 5]
    RR -->|score >= 0.15| LLM[Groq gpt-oss-120b]
    LLM -->|answer + citations| UI2
  end
```

## Providers

| Concern | Provider | Why |
|---|---|---|
| Vector DB | Pinecone serverless (free Starter) | Hosted, metadata filtering, cosine, namespaces |
| Embeddings | Cohere `embed-english-v3.0` (1024-d) | Separate `search_document` / `search_query` input types |
| Reranker | Cohere `rerank-english-v3.0` | Scores also drive no-answer gating |
| LLM | Groq `openai/gpt-oss-120b` | Fast, free tier |
| Host | Render free (Docker) | Health check at `/api/health` |

## Index config / schema

- Index: `mini-rag` (serverless, aws/us-east-1), 1024 dims, cosine, namespace `default`
- Metadata: `doc_id`, `title`, `source`, `section`, `position`, `text`
- Upsert: point id = UUIDv5(`doc_id:position`), where `doc_id` = SHA-1 of the text. Re-submitting the same text **overwrites instead of duplicating**.

## Chunking

Word-window approximation of tokens (words x 1.3). Default is 1,000 tokens with 12% overlap, so context isn't lost at chunk boundaries. Section metadata comes from the nearest preceding Markdown heading. Tunable via env vars `CHUNK_TOKENS` and `CHUNK_OVERLAP_PCT`.

## Retrieval pipeline

1. **Dense search:** embed the query (`search_query`) and fetch the top **20** by cosine similarity. This favors recall.
2. **MMR (lambda 0.6):** reorders candidates to balance relevance and diversity, so near-duplicate chunks don't crowd out other useful ones.
3. **Cohere Rerank:** a cross-encoder picks the top **5**. Anything below relevance **0.15** is dropped. This favors precision.
4. **Generation:** the LLM answers only from the surviving passages and cites them as `[n]`.
5. **No-answer handling:** if nothing survives the threshold, or the LLM returns `NO_ANSWER`, the UI shows a clear "No answer found" state.

## Design decisions

- **Grounded answers only.** The prompt restricts the LLM to retrieved passages, and a rerank-score threshold blocks weak context before the LLM sees it.
- **Idempotent ingestion.** Deterministic IDs mean re-uploading the same document doesn't create duplicates.
- **Keys stay server-side.** The browser only talks to the FastAPI backend.
- **No RAG framework.** Built directly on FastAPI, the Pinecone SDK and httpx, with no LangChain or LlamaIndex and no copied template. Every step is visible and testable.
- **Provider errors are readable.** Rate limits and upstream failures return a clear 502 message instead of a stack trace.

## Quick start

```bash
cp .env.example .env        # fill in the 3 keys below
pip install -r requirements.txt
set -a; source .env; set +a
uvicorn app.main:app --reload
pytest                      # unit tests (chunking, MMR)
python eval/run_eval.py http://localhost:8000   # gold-set eval
```

| Variable | Purpose |
|---|---|
| `PINECONE_API_KEY` | Vector DB access |
| `COHERE_API_KEY` | Embeddings + reranking |
| `GROQ_API_KEY` | LLM generation |

**Deploy:** push to GitHub, create a Render "Blueprint" from the repo (`render.yaml`), and add the three secrets.

## Evaluation

`eval/gold.json` holds 5 Q/A pairs over `eval/sample_doc.md` (4 answerable, 1 deliberately unanswerable). `eval/run_eval.py` reports:

- **Success rate:** did the app answer, or correctly refuse, as expected?
- **Retrieval hit-rate:** a precision/recall proxy. Does a returned source contain the expected facts?

Run against the deployed app:

```bash
python eval/run_eval.py https://mini-rag-u3kl.onrender.com
```

**Result (live deployment):**

```
PASS - How long do I have to return an unused bicycle?
PASS - How long is the warranty on e-bike batteries?
PASS - What torque should I use for the stem bolts?
PASS - What hours is support open?
PASS - Do Aurora bikes come with free lifetime tire replacement?

Success rate: 5/5   Retrieval hit-rate: 4/4
```

The last question is the deliberately unanswerable one. A PASS there means the app correctly returned "No answer found" instead of making something up.

## Limitations

- Pinecone is eventually consistent, so a query within a second or two of indexing may miss the newest chunks.
- Cohere trial keys are rate limited (about 100 calls/min).
- Render free instances sleep after inactivity (about 30-50 s cold start).
- Token counts are approximate (word-based). Real usage and a rough cost come from Groq's response.
- Only UTF-8 text/Markdown uploads. PDF parsing is not supported yet.
- No auth and a shared collection, so anyone can index text.

## Next steps

- Per-session namespaces and rate limiting
- PDF / HTML loaders
- Hybrid search (BM25 + dense)
- Streaming answers
- Larger gold set with automatic faithfulness scoring (Ragas)
