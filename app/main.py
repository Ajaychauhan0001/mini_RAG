import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

from . import rag  # noqa: E402  (after load_dotenv)

STATIC = Path(__file__).resolve().parent.parent / "static"
app = FastAPI(title="Mini RAG")


class IngestReq(BaseModel):
    text: str = Field(min_length=1, max_length=500_000)
    title: str = Field(default="Pasted text", min_length=1, max_length=200)
    chunk_tokens: int = Field(default=900, ge=50, le=2000)
    overlap_pct: float = Field(default=0.12, ge=0, le=0.5)


class QueryReq(BaseModel):
    query: str = Field(min_length=1, max_length=1000)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t = time.time()
    resp = await call_next(request)
    log.info("%s %s -> %s (%dms)", request.method, request.url.path, resp.status_code,
             int((time.time() - t) * 1000))
    return resp


@app.exception_handler(rag.ProviderError)
async def provider_error(_: Request, exc: rag.ProviderError):
    return JSONResponse(status_code=502, content={"error": str(exc)})


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    log.exception("unhandled error")
    return JSONResponse(status_code=500, content={"error": "Internal server error"})


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/ingest")
def ingest(req: IngestReq):
    return rag.ingest(req.text, req.title.strip(), req.chunk_tokens, req.overlap_pct)


@app.post("/api/query")
def query(req: QueryReq):
    if not req.query.strip():
        raise HTTPException(400, "Query is empty")
    return rag.answer(req.query.strip())


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
