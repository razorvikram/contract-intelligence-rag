"""
FastAPI front end for the contract engine.

  GET  /          upload page
  GET  /health    liveness + which LLM backend is configured
  POST /ask       multipart: file + question  -> grounded answer with page citations
  POST /report    multipart: file             -> 5-section risk report (Markdown)

Run locally:  uvicorn app:app --reload
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

import contract_engine as ce
import llm_client

MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024
ALLOWED = {".pdf", ".docx", ".txt", ".md"}
CACHE_SIZE = 8
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Contract Intelligence & Legal Risk Analysis Engine", version="1.1")
_cache: "OrderedDict[str, ce.ContractIndex]" = OrderedDict()


async def _index_for(upload: UploadFile) -> ce.ContractIndex:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Unsupported file type {suffix or '(none)'}; use PDF, DOCX or TXT")
    data = await upload.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File larger than {MAX_BYTES // (1024 * 1024)} MB")

    # Same document uploaded twice (ask several questions) -> reuse the index, skip re-embedding.
    key = hashlib.sha256(data).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{Path(upload.filename).stem[:80] or 'document'}{suffix}"
        path.write_bytes(data)
        try:
            idx = ce.ContractIndex(path)
        except ValueError as exc:  # scanned PDF, nothing to index, bad type
            raise HTTPException(422, str(exc)) from None
    _cache[key] = idx
    if len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return idx


def _llm_call(fn, *args):
    try:
        return fn(*args)
    except RuntimeError as exc:  # missing key, provider error, rate limit after retries
        raise HTTPException(502, f"LLM backend error: {exc}") from None


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "llm": f"{llm_client.provider()}:{llm_client.model_name()}"}


@app.post("/ask")
async def ask(file: UploadFile = File(...), question: str = Form(...)):
    question = question.strip()
    if not question:
        raise HTTPException(400, "Question is empty")
    idx = await _index_for(file)
    return _llm_call(ce.ask, idx, question[:1000])


@app.post("/report")
async def report(file: UploadFile = File(...)):
    idx = await _index_for(file)
    return _llm_call(ce.risk_report, idx)
