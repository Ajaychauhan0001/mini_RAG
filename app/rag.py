"""RAG pipeline: Cohere embeddings -> Pinecone -> MMR -> Cohere Rerank -> Cohere Command LLM.

All providers are called over plain REST via httpx, so there are no SDK version
issues. API keys are read from environment variables (server-side only).
"""
import logging
import math
import os
import time
import uuid

import httpx

from .chunking import chunk_text, est_tokens

log = logging.getLogger("rag")

COHERE_URL = "https://api.cohere.com/v2"

# Rough public list prices (USD) used only for the on-screen cost estimate.
PRICE_EMBED_PER_1M_TOK = 0.10
PRICE_RERANK_PER_SEARCH = 0.002
PRICE_LLM_IN_PER_1M_TOK = 2.50   # rough guess, check Cohere pricing
PRICE_LLM_OUT_PER_1M_TOK = 10.00


class ProviderError(Exception):
    pass


def cfg():
    """Read config at call time so .env loading order never matters."""
    return {
        "cohere_key": os.environ.get("COHERE_API_KEY", ""),
        "pinecone_key": os.environ.get("PINECONE_API_KEY", ""),
        # Index host from the Pinecone dashboard, e.g. mini-rag-abc123.svc.aped-xxxx.pinecone.io
        "pinecone_host": os.environ.get("PINECONE_INDEX_HOST", "").replace("https://", "").rstrip("/"),
        "namespace": os.environ.get("PINECONE_NAMESPACE", "mini_rag"),
        "embed_model": os.environ.get("EMBED_MODEL", "embed-english-v3.0"),
        "embed_dim": int(os.environ.get("EMBED_DIM", "1024")),
        "rerank_model": os.environ.get("RERANK_MODEL", "rerank-v3.5"),
        "llm_model": os.environ.get("LLM_MODEL", "command-a-plus-05-2026"),
        "fetch_k": int(os.environ.get("FETCH_K", "20")),
        "mmr_k": int(os.environ.get("MMR_K", "12")),
        "mmr_lambda": float(os.environ.get("MMR_LAMBDA", "0.7")),
        "top_n": int(os.environ.get("RERANK_TOP_N", "5")),
        "min_relevance": float(os.environ.get("MIN_RELEVANCE", "0.1")),
    }


def check_config():
    c = cfg()
    missing = [n for n, v in [
        ("COHERE_API_KEY", c["cohere_key"]),
        ("PINECONE_API_KEY", c["pinecone_key"]),
        ("PINECONE_INDEX_HOST", c["pinecone_host"]),
    ] if not v]
    if missing:
        raise ProviderError("Server is missing env vars: " + ", ".join(missing))
    return c


def _post(url, headers, json, provider, method="POST"):
    try:
        r = httpx.request(method, url, headers=headers, json=json, timeout=60)
    except httpx.HTTPError as e:
        log.error("%s network error: %s", provider, e)
        raise ProviderError(f"{provider} is unreachable") from e
    if r.status_code >= 400:
        log.error("%s HTTP %s: %s", provider, r.status_code, r.text[:300])
        raise ProviderError(f"{provider} returned HTTP {r.status_code}")
    return r.json()


# ---------- Embeddings ----------
def embed(texts, input_type, c):
    """Returns (vectors, estimated_tokens). Cohere allows 96 texts per call."""
    vectors = []
    for i in range(0, len(texts), 96):
        batch = texts[i:i + 96]
        data = _post(
            f"{COHERE_URL}/embed",
            {"Authorization": f"Bearer {c['cohere_key']}"},
            {
                "model": c["embed_model"],
                "texts": batch,
                "input_type": input_type,
                "embedding_types": ["float"],
            },
            "Cohere embed",
        )
        vectors.extend(data["embeddings"]["float"])
    return vectors, sum(est_tokens(t) for t in texts)


# ---------- Pinecone (data-plane REST, index created once in the dashboard) ----------
def _pc_headers(c):
    return {"Api-Key": c["pinecone_key"], "X-Pinecone-Api-Version": "2025-10"}


def _pc_url(c, path):
    return f"https://{c['pinecone_host']}{path}"


def ingest(text, title, chunk_tokens=900, overlap_pct=0.12):
    c = check_config()
    t0 = time.time()
    chunks = chunk_text(text, chunk_tokens, overlap_pct)
    if not chunks:
        raise ProviderError("No text to ingest")
    vectors, tokens = embed([ch["text"] for ch in chunks], "search_document", c)

    # Deterministic ids (source + position) => re-ingesting the same title
    # overwrites chunks instead of duplicating them (idempotent upsert).
    points = []
    for ch, vec in zip(chunks, vectors):
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{title}::{ch['position']}"))
        points.append({
            "id": pid,
            "values": vec,
            "metadata": {
                "source": title,
                "title": title,
                "section": ch["section"],
                "position": ch["position"],
                "text": ch["text"],
            },
        })
    for i in range(0, len(points), 64):
        _post(
            _pc_url(c, "/vectors/upsert"),
            _pc_headers(c),
            {"vectors": points[i:i + 64], "namespace": c["namespace"]},
            "Pinecone upsert",
        )
    ms = int((time.time() - t0) * 1000)
    log.info("ingested title=%r chunks=%d ms=%d", title, len(chunks), ms)
    return {
        "title": title,
        "chunks": len(chunks),
        "latency_ms": ms,
        "est_embed_tokens": tokens,
        "est_cost_usd": round(tokens / 1e6 * PRICE_EMBED_PER_1M_TOK, 6),
    }


def _cos(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if not na or not nb:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def mmr(query_vec, cands, k, lam):
    """Maximal Marginal Relevance over candidates (each has 'vector')."""
    selected, remaining = [], list(cands)
    rel = {id(x): _cos(query_vec, x["vector"]) for x in cands}
    while remaining and len(selected) < k:
        def score(x):
            div = max((_cos(x["vector"], s["vector"]) for s in selected), default=0.0)
            return lam * rel[id(x)] - (1 - lam) * div
        best = max(remaining, key=score)
        selected.append(best)
        remaining.remove(best)
    return selected


def retrieve(query, c):
    qvecs, tokens = embed([query], "search_query", c)
    qv = qvecs[0]
    data = _post(
        _pc_url(c, "/query"),
        _pc_headers(c),
        {"vector": qv, "topK": c["fetch_k"], "includeMetadata": True,
         "includeValues": True, "namespace": c["namespace"]},
        "Pinecone query",
    )
    pts = data.get("matches", [])
    cands = [{"vector": p["values"], "payload": p["metadata"], "score": p["score"]} for p in pts]
    return mmr(qv, cands, c["mmr_k"], c["mmr_lambda"]), tokens, len(cands)


def rerank(query, cands, c):
    if not cands:
        return []
    data = _post(
        f"{COHERE_URL}/rerank",
        {"Authorization": f"Bearer {c['cohere_key']}"},
        {
            "model": c["rerank_model"],
            "query": query,
            "documents": [x["payload"]["text"] for x in cands],
            "top_n": min(c["top_n"], len(cands)),
        },
        "Cohere rerank",
    )
    out = []
    for r in data["results"]:
        item = cands[r["index"]]
        out.append({**item["payload"], "relevance": round(r["relevance_score"], 4)})
    return out


SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages provided. "
    "Cite every claim with inline markers like [1] or [2][3] matching the passage numbers. "
    "If the passages do not contain the answer, reply with exactly: NO_ANSWER. "
    "Do not use outside knowledge. Be concise."
)


def generate(query, sources, c):
    context = "\n\n".join(
        f"[{i}] ({s['title']} - {s['section']})\n{s['text']}" for i, s in enumerate(sources, 1)
    )
    data = _post(
        f"{COHERE_URL}/chat",
        {"Authorization": f"Bearer {c['cohere_key']}"},
        {
            "model": c["llm_model"],
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
        },
        "Cohere chat",
    )
    tokens = data.get("usage", {}).get("tokens", {})
    usage = {"prompt_tokens": tokens.get("input_tokens", 0),
             "completion_tokens": tokens.get("output_tokens", 0)}
    parts = data["message"]["content"]
    text = "".join(p.get("text", "") for p in parts if p.get("type", "text") == "text")
    return text.strip(), usage


NO_ANSWER_TEXT = "I couldn't find an answer to that in the ingested documents."


def answer(query):
    c = check_config()
    t0 = time.time()
    timings = {}

    t = time.time()
    cands, embed_tokens, n_fetched = retrieve(query, c)
    timings["retrieve_ms"] = int((time.time() - t) * 1000)

    t = time.time()
    sources = rerank(query, cands, c)
    timings["rerank_ms"] = int((time.time() - t) * 1000)

    if not sources or sources[0]["relevance"] < c["min_relevance"]:
        log.info("no-answer (low relevance) query=%r", query)
        return {
            "answer": NO_ANSWER_TEXT, "no_answer": True, "sources": sources,
            "timings": {**timings, "total_ms": int((time.time() - t0) * 1000)},
            "usage": {}, "est_cost_usd": round(embed_tokens / 1e6 * PRICE_EMBED_PER_1M_TOK + PRICE_RERANK_PER_SEARCH, 6),
        }

    t = time.time()
    text, usage = generate(query, sources, c)
    timings["llm_ms"] = int((time.time() - t) * 1000)

    no_answer = "NO_ANSWER" in text
    if no_answer:
        text = NO_ANSWER_TEXT
    p, o = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    cost = (embed_tokens / 1e6 * PRICE_EMBED_PER_1M_TOK + PRICE_RERANK_PER_SEARCH
            + p / 1e6 * PRICE_LLM_IN_PER_1M_TOK + o / 1e6 * PRICE_LLM_OUT_PER_1M_TOK)
    timings["total_ms"] = int((time.time() - t0) * 1000)
    log.info("query=%r fetched=%d sources=%d ms=%d", query, n_fetched, len(sources), timings["total_ms"])
    return {
        "answer": text, "no_answer": no_answer, "sources": sources, "timings": timings,
        "usage": {"embed_tokens_est": embed_tokens, "llm_prompt_tokens": p, "llm_completion_tokens": o},
        "est_cost_usd": round(cost, 6),
    }