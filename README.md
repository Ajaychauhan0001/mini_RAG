# Mini RAG

A small, production-minded RAG app: paste text, store it in a **cloud vector DB**, retrieve with **MMR + reranker**, and get an **LLM answer with inline citations**.

- **Live URL:** [https://mini-rag-6ocn.onrender.com](https://mini-rag-6ocn.onrender.com)
- **Resume:** [Ajay Chauhan Resume (PDF)](https://drive.google.com/file/d/1HVJpdjO1rwQFM_BVUDbKxktLnFcrmE1f/view?usp=sharing)

## Architecture

```mermaid
flowchart LR
    U[Browser UI<br/>paste text / ask] -->|POST /api/ingest| API[FastAPI on Render]
    U -->|POST /api/query| API
    API -->|chunk 900 tok, 12% overlap| CH[Chunker]
    CH -->|texts| EMB[Cohere embed-english-v3.0<br/>1024-d]
    EMB -->|vectors + metadata<br/>upsert| QD[(Pinecone serverless<br/>index mini-rag, ns mini_rag)]
    API -->|query vector, top 20| QD
    QD -->|20 candidates + vectors| MMR[MMR lambda=0.7 -> 12]
    MMR --> RR[Cohere Rerank v3.5 -> top 5]
    RR --> LLM[Cohere Command<br/>grounded prompt]
    LLM -->|answer with citations 1 2 ...| API
    API --> U
```

Flow: **query -> embed -> Pinecone top-k -> MMR -> rerank -> LLM answer with inline `[n]` citations -> sources panel.**

## Providers

| Stage | Provider | Model |
|---|---|---|
| Vector DB (hosted) | Pinecone Serverless (free Starter plan) | cosine, 1024-d |
| Embeddings | Cohere | `embed-english-v3.0` |
| Reranker | Cohere | `rerank-v3.5` |
| LLM | Cohere Chat | `command-a-plus-05-2026` |
| Host | Render (free web service) | FastAPI + static page |

All calls are plain REST via `httpx`. API keys live only on the server (env vars).

## Index config

| Setting | Value |
|---|---|
| Index / namespace | index `mini-rag` (created once with `python create_index.py`), namespace `mini_rag` (`PINECONE_NAMESPACE`) |
| Dimensionality | 1024 (`EMBED_DIM`, must match the embedding model) |
| Distance | Cosine |
| Point id | `uuid5(title::position)` -> deterministic |
| Upsert strategy | Idempotent upsert in batches of 64; re-ingesting the same title overwrites its chunks instead of duplicating them. The index is created once with `create_index.py` (dense, dimension 1024, cosine, serverless AWS us-east-1). |
| Payload (metadata) | `source`, `title`, `section`, `position`, `text` |

## Chunking

- Size: **900 tokens** (spec range 800-1,200), overlap **12%** (spec 10-15%).
- Section-aware: markdown headings (`#`, `##`, ...) start a new section; chunks never cross a section boundary. Text without headings is one section.
- Token count is estimated (1 token ~ 0.75 words) to avoid a tokenizer dependency.
- Metadata stored per chunk: source, title, section, position (used for citations).

## Retriever + reranker settings

| Step | Setting |
|---|---|
| Vector search | top `FETCH_K=20` by cosine |
| MMR | lambda `0.7`, select `MMR_K=12` (done client-side on returned vectors) |
| Reranker | Cohere Rerank, keep `RERANK_TOP_N=5` |
| No-answer | If best rerank score < `MIN_RELEVANCE=0.1`, skip the LLM and say nothing relevant was found. The LLM is also told to output `NO_ANSWER` when the passages don't contain the answer. |

## Quick start (local)

```bash
git clone <your repo> && cd mini-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # fill in COHERE_API_KEY and PINECONE_API_KEY
python create_index.py   # creates the Pinecone index, prints PINECONE_INDEX_HOST -> put it in .env
uvicorn app.main:app --reload
# open http://localhost:8000
```

Get free keys: [Cohere](https://dashboard.cohere.com), [Pinecone](https://app.pinecone.io) (copy the API key from the dashboard; the index itself is created by `create_index.py`, so do not use the dashboard's integrated-embedding form: this app sends its own Cohere vectors, so the index must be a plain dense index, dimension 1024, cosine).

## Deploy (Render, free)

1. Push this repo to a **public** GitHub repo.
2. Render -> New -> Blueprint (reads `render.yaml`) or New Web Service with:
   build `pip install -r requirements.txt`, start `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
3. Add the env vars `COHERE_API_KEY`, `PINECONE_API_KEY`, `PINECONE_INDEX_HOST` (and optionally `LLM_MODEL=command-a-plus-05-2026`) in the dashboard. Run `create_index.py` locally once first to get the host.
4. Open the URL, confirm the first screen loads without console errors, then paste `eval/sample_doc.md` and ask a question.

## API

- `POST /api/ingest` `{text, title?, chunk_tokens?, overlap_pct?}` -> chunk count, latency, est. tokens/cost
- `POST /api/query` `{query}` -> `{answer, no_answer, sources[], timings, usage, est_cost_usd}`
- `GET /api/health`

## Evaluation (gold set)

`eval/gold.json` has 5 Q/A pairs over `eval/sample_doc.md`. Run against your deployed or local app:

```bash
python eval/run_eval.py https://YOUR-URL.onrender.com
```

It reports precision@1 (correct section is the top reranked source), recall@5 (correct section appears in the 5 sources) and answer success-rate (answer contains an expected keyword, has an inline citation, and is not a no-answer). Results are written to `eval/results.md`.

**My results:** precision@1 5/5 (100%), recall@5 5/5 (100%), answer success 5/5 (100%), measured on a 6-chunk sample document with `chunk_tokens=150` so each section is its own chunk. The set is small and the document is short, so this confirms the pipeline works end to end but is not a measure of accuracy on large or noisy corpora.

## Production-minded details

- Env-var config, `.env.example`, keys never sent to the browser.
- Input validation (length limits) and clear JSON errors (`502` when a provider fails, `500` otherwise, no key leakage).
- Request logging (method, path, status, ms) and per-query retrieval logs.
- UI escapes all content (uses `textContent`), shows timing and rough token/cost estimates.

## Remarks (limits, trade-offs, next steps)

- **Free-tier limits:** Render free services sleep after inactivity (first request can take ~30-60 s); Cohere trial keys are rate-limited, so heavy use returns a 502 with a clear message.
- **Token estimates are approximate** (word-based), and cost numbers use public list prices as a rough guide only.
- **MMR is client-side** on 20 fetched vectors: simple and provider-agnostic, but it moves ~20 x 1024 floats per query. A server-side MMR or smaller `FETCH_K` would cut payload.
- **One shared namespace, no auth/multi-tenancy:** everyone's text is searchable by everyone. Next step: per-session Pinecone namespace.
- **Only plain text/markdown upload.** PDF/DOCX parsing would be the next addition.
- **Next steps:** streaming answers, hybrid (BM25 + dense) search, a larger eval set with LLM-as-judge faithfulness checks, and a delete/list-documents endpoint.

## Attribution

Built for this assessment with the help of an AI coding assistant (Claude). I set up the providers, ran, debugged and tested it, and deployed it myself. It uses the public REST docs of Pinecone and Cohere; no third-party repo or template was copied.
