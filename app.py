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

import threading

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import contract_engine as ce
import llm_client

MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024
ALLOWED = {".pdf", ".docx", ".txt", ".md"}
CACHE_SIZE = 8
ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
# Public sample contracts bundled in the image, so visitors can try the demo without a file.
def _sample_path(fname: str) -> Path:
    in_image = ROOT / "samples" / fname          # Docker copies them here
    return in_image if in_image.exists() else ROOT / fname  # repo root when run locally


SAMPLES = {"apple": _sample_path("Apple_contract.pdf"),
           "google": _sample_path("google_terms_of_service_en_in.pdf")}

app = FastAPI(title="Contract Intelligence & Legal Risk Analysis Engine", version="1.2")
# The instant-loading front page lives on GitHub Pages and calls this API cross-origin.
app.add_middleware(CORSMiddleware, allow_methods=["GET", "POST"], allow_headers=["*"],
                   allow_origins=[o.strip() for o in os.environ.get(
                       "CORS_ORIGINS", "https://razorvikram.github.io").split(",") if o.strip()])
_cache: "OrderedDict[str, ce.ContractIndex]" = OrderedDict()
_sample_idx: dict[str, ce.ContractIndex] = {}
_warm = {"ready": False, "error": None}


def _warm_up():
    """After a cold start, load the embedder and index the samples in the background, so
    /health answers immediately and the first sample question does not pay for indexing."""
    try:
        for name, path in SAMPLES.items():
            if path.exists():
                _sample_idx[name] = ce.ContractIndex(path)
        _warm["ready"] = True
    except Exception as exc:  # noqa: BLE001 - report, never crash the server
        _warm["error"] = str(exc)[:200]


@app.on_event("startup")
def _start_warm_up():
    if os.environ.get("WARM_UP", "1") == "1":
        threading.Thread(target=_warm_up, daemon=True).start()


def _sample_index(name: str) -> ce.ContractIndex:
    if name not in SAMPLES or not SAMPLES[name].exists():
        raise HTTPException(404, f"Unknown sample {name!r}; use one of {sorted(SAMPLES)}")
    if name not in _sample_idx:
        _sample_idx[name] = ce.ContractIndex(SAMPLES[name])
    return _sample_idx[name]


async def _resolve(file: UploadFile | None, sample: str | None) -> ce.ContractIndex:
    if sample:
        return _sample_index(sample.strip().lower())
    if file is None:
        raise HTTPException(400, "Send a file or choose a sample")
    return await _index_for(file)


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
    return {"status": "ok", "llm": f"{llm_client.provider()}:{llm_client.model_name()}",
            "samples_ready": _warm["ready"], "warm_up_error": _warm["error"]}


@app.get("/samples")
def samples():
    return {"samples": [n for n, p in SAMPLES.items() if p.exists()]}


@app.post("/ask")
async def ask(question: str = Form(...), file: UploadFile | None = File(None),
              sample: str | None = Form(None)):
    question = question.strip()
    if not question:
        raise HTTPException(400, "Question is empty")
    idx = await _resolve(file, sample)
    return _llm_call(ce.ask, idx, question[:1000])


@app.post("/report")
async def report(file: UploadFile | None = File(None), sample: str | None = Form(None)):
    idx = await _resolve(file, sample)
    return _llm_call(ce.risk_report, idx)
