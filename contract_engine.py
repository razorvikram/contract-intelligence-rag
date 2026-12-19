"""
Contract Intelligence & Legal Risk Analysis Engine (RAG).

  load (PDF / DOCX / TXT, page-aware)
  -> chunk on paragraph/sentence boundaries with overlap
  -> embed (sentence-transformers all-MiniLM-L6-v2, normalised)
  -> FAISS inner-product index (= cosine similarity)
  -> retrieve top-k with page citations
  -> LLM via Ollama (local) or Groq (cloud), grounded prompt

Usage:
  python contract_engine.py report  <file>            # full risk report -> reports/<file>_risk_report.md
  python contract_engine.py ask     <file> "question" # grounded Q&A with page citations
  python contract_engine.py batch                     # risk report for every PDF/DOCX in this folder

Env: LLM_PROVIDER ("ollama" default, or "groq" with GROQ_API_KEY), OLLAMA_MODEL (default "mistral"),
     GROQ_MODEL (default openai/gpt-oss-120b), EMBED_MODEL (default all-MiniLM-L6-v2)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"

CHUNK_CHARS = 900       # ~150-200 words: small enough to be specific, big enough to hold a clause
OVERLAP_CHARS = 150     # carries the end of one chunk into the next so clauses are not cut in half
TOP_K = 5
KEYWORD_WEIGHT = 1.0    # weight of the TF-IDF ranking in hybrid RRF (vector ranking = 1.0)
# Default retrieval mode, chosen by eval/run_eval.py on 30 labelled questions (19 Dec 2026):
# vector hit@5 0.90 vs hybrid 0.80 at every keyword weight tried (0.2-1.0). Hybrid only ranked
# better on exact legal terms (MRR 0.90 vs 0.85) and still missed more, so vector is the default.
DEFAULT_MODE = os.environ.get("RETRIEVAL_MODE", "vector")

# Risk areas searched one by one for the full report, so the LLM sees evidence
# for every area instead of only the 5 chunks closest to one generic question.
RISK_QUERIES = {
    "Liability & warranties": "limitation of liability, disclaimer of warranties, damages cap",
    "Indemnification": "indemnify, hold harmless, defend against claims",
    "Termination": "termination, suspension of account, ending the agreement, notice period",
    "Payment & fees": "fees, payment, charges, refunds, price changes, taxes",
    "Data privacy": "personal data, privacy, data collection, processing, sharing with third parties",
    "Intellectual property": "intellectual property, licence grant, ownership, content rights",
    "Changes to terms": "modify these terms, changes to the agreement, updates without notice",
    "Disputes & governing law": "governing law, jurisdiction, arbitration, dispute resolution, courts",
}


@dataclass
class Chunk:
    text: str
    page: int | None  # 1-based page for PDFs; None for DOCX/TXT


# ---------------------------------------------------------------- loading
def load_document(path: Path) -> list[tuple[int | None, str]]:
    """Returns [(page_number, text), ...]."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        # PyMuPDF keeps ligatures intact; pypdf turned "conflict" into "con ict" and
        # "officers" into "o cers" on the Google ToS, which broke keyword and vector search.
        try:
            import pymupdf
            with pymupdf.open(str(path)) as doc:
                pages = [(i + 1, page.get_text()) for i, page in enumerate(doc)]
        except ImportError:
            from pypdf import PdfReader
            pages = [(i + 1, (p.extract_text() or "")) for i, p in enumerate(PdfReader(str(path)).pages)]
        empty = sum(1 for _, t in pages if not t.strip())
        if empty == len(pages):
            raise ValueError(f"{path.name}: no extractable text. It is probably scanned; run OCR first.")
        if empty:
            print(f"warning: {empty} of {len(pages)} pages have no text (scanned images?)", file=sys.stderr)
        return pages
    if suffix == ".docx":
        import docx
        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:  # forms keep most of their content in tables
            for row in table.rows:
                cells = []
                for c in row.cells:
                    if c.text.strip() and c.text not in cells:
                        cells.append(c.text.strip())
                parts.append(" | ".join(cells))
        return [(None, "\n".join(p for p in parts if p.strip()))]
    if suffix in (".txt", ".md"):
        return [(None, path.read_text(encoding="utf-8", errors="ignore"))]
    raise ValueError(f"Unsupported file type: {suffix}")


def clean(text: str) -> str:
    text = text.replace(" ", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)      # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_pages(pages: list[tuple[int | None, str]]) -> list[Chunk]:
    """Split on sentence/paragraph boundaries, keep page numbers, overlap neighbours."""
    chunks: list[Chunk] = []
    carry = ""  # tail of the previous page: clauses often run across a page break
    for page, raw in pages:
        text = clean(raw)
        if not text:
            continue
        sentences = re.split(r"(?<=[.!?;:])\s+|\n{2,}", text)
        # Without this, "California law will govern all" (end of p.15) and "disputes arising
        # out of these terms" (top of p.16) landed in different chunks and the governing-law
        # question was answered "Not stated" (found 19 Dec 2026).
        current = carry
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            if current and len(current) + len(s) + 1 > CHUNK_CHARS:
                chunks.append(Chunk(current, page))
                current = current[-OVERLAP_CHARS:]
                current = current[current.find(" ") + 1:] if " " in current else current
            current = f"{current} {s}".strip()
            while len(current) > CHUNK_CHARS * 1.5:  # a single huge "sentence" (tables, lists)
                chunks.append(Chunk(current[:CHUNK_CHARS], page))
                current = current[CHUNK_CHARS - OVERLAP_CHARS:]
        if current and current != carry:
            chunks.append(Chunk(current, page))
        tail = current[-OVERLAP_CHARS:]
        carry = tail[tail.find(" ") + 1:] if " " in tail else tail
    return chunks


# ---------------------------------------------------------------- index
_EMBEDDERS: dict[str, object] = {}


class _OnnxEmbedder:
    """all-MiniLM-L6-v2 through ONNX Runtime (fastembed). Same vectors as sentence-transformers
    (cosine 1.000 on a parity check) without PyTorch: the Docker image drops ~1 GB and the
    cold start on scale-to-zero falls accordingly."""

    def __init__(self, name: str):
        from fastembed import TextEmbedding
        repo = name if "/" in name else f"sentence-transformers/{name}"
        self.model = TextEmbedding(repo, cache_dir=os.environ.get("FASTEMBED_CACHE"))

    def encode(self, texts, **_):
        v = np.asarray(list(self.model.embed(list(texts))), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class _TorchEmbedder:
    def __init__(self, name: str):
        import torch
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name, device="cuda" if torch.cuda.is_available() else "cpu")

    def encode(self, texts, **_):
        return self.model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True,
                                 show_progress_bar=False)


def get_embedder(name: str):
    """Load each embedding model once per process (the web app indexes many uploads).
    EMBED_BACKEND=onnx (default when fastembed is installed) or torch."""
    if name not in _EMBEDDERS:
        backend = os.environ.get("EMBED_BACKEND")
        if backend is None:
            import importlib.util
            backend = "onnx" if importlib.util.find_spec("fastembed") else "torch"
        _EMBEDDERS[name] = _OnnxEmbedder(name) if backend == "onnx" else _TorchEmbedder(name)
    return _EMBEDDERS[name]


class ContractIndex:
    def __init__(self, path: Path):
        import faiss

        self.path = path
        self.pages = load_document(path)
        self.chunks = chunk_pages(self.pages)
        if not self.chunks:
            raise ValueError(f"{path.name}: nothing to index")
        self.embed_model = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")
        self.embedder = get_embedder(self.embed_model)
        vectors = self.embedder.encode([c.text for c in self.chunks])
        # Normalised vectors + inner product = cosine similarity.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors.astype(np.float32))

        # Keyword index. Pure vector search missed the Apple refund clause (p.4) for
        # "Can I get a refund?"; exact-term matching catches words like "refund".
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.tfidf_matrix = self.tfidf.fit_transform([c.text for c in self.chunks])

    def retrieve(self, query: str, k: int = TOP_K, pool: int = 20,
                 mode: str | None = None, kw_weight: float | None = None) -> list[tuple[Chunk, float]]:
        """mode="vector" (default, see DEFAULT_MODE), "keyword" (TF-IDF) or "hybrid"
        (both rankings merged with Reciprocal Rank Fusion)."""
        mode = mode or DEFAULT_MODE
        if mode not in ("hybrid", "vector", "keyword"):
            raise ValueError(f"unknown retrieval mode {mode!r}")
        n = self.index.ntotal
        pool = min(pool, n)  # asking FAISS for more than it has returns -1 indices
        q = self.embedder.encode([query])
        vec_scores, vec_ids = self.index.search(q.astype(np.float32), pool)
        vector_rank = [int(i) for i in vec_ids[0] if i >= 0]
        cosine = {int(i): float(s) for i, s in zip(vec_ids[0], vec_scores[0]) if i >= 0}

        kw = (self.tfidf_matrix @ self.tfidf.transform([query]).T).toarray().ravel()
        keyword_rank = [int(i) for i in np.argsort(-kw)[:pool] if kw[i] > 0]

        # RRF: score = sum of 1/(60 + rank) over both lists. Rank-based, so the two
        # very different score scales never need to be compared directly.
        w = KEYWORD_WEIGHT if kw_weight is None else kw_weight
        rankings = {"hybrid": ((vector_rank, 1.0), (keyword_rank, w)), "vector": ((vector_rank, 1.0),),
                    "keyword": ((keyword_rank, 1.0),)}[mode]
        fused: dict[int, float] = {}
        for ranking, weight in rankings:
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + weight / (60 + rank)
        best = sorted(fused, key=fused.get, reverse=True)[:min(k, n)]
        # Report cosine similarity (0-1) as the readable score, plus keyword hit for filtering.
        return [(self.chunks[i], max(cosine.get(i, 0.0), float(kw[i]))) for i in best]


def cite(chunk: Chunk) -> str:
    return f"p.{chunk.page}" if chunk.page else "doc"


def format_context(hits: list[tuple[Chunk, float]]) -> str:
    return "\n\n---\n\n".join(f"[{cite(c)}] {c.text}" for c, _ in hits)


# ---------------------------------------------------------------- LLM
def llm(prompt: str) -> str:
    """Ollama locally, Groq in the cloud: see llm_client.py (LLM_PROVIDER)."""
    import llm_client
    return llm_client.chat(prompt)


def llm_label() -> str:
    import llm_client
    return f"{llm_client.provider()}:{llm_client.model_name()}"


def ask(idx: ContractIndex, question: str) -> dict:
    hits = idx.retrieve(question)
    prompt = f"""You are a legal analyst answering questions about ONE contract.
Answer ONLY from the excerpts below. Cite the page tag for every claim, e.g. [p.3].
If the excerpts do not contain the answer, reply exactly: "Not stated in the provided contract excerpts."
Do not give general legal advice beyond what the contract says.

EXCERPTS:
{format_context(hits)}

QUESTION: {question}"""
    return {"question": question, "answer": llm(prompt),
            "sources": [{"cite": cite(c), "score": round(s, 3), "page": c.page,
                         "excerpt": c.text[:420]} for c, s in hits]}


def risk_report(idx: ContractIndex) -> dict:
    """Retrieve evidence per risk area (multi-query), de-duplicate, then one structured prompt."""
    seen, evidence = set(), []
    for area, query in RISK_QUERIES.items():
        for chunk, score in idx.retrieve(query, k=3):
            key = id(chunk)
            if key not in seen and score > 0.2:  # skip chunks that are not really about this area
                seen.add(key)
                evidence.append((area, chunk, score))
    evidence = evidence[:20]
    context = "\n\n---\n\n".join(f"[{cite(c)} | {area}] {c.text}" for area, c, _ in evidence)

    prompt = f"""You are a senior legal risk analyst reviewing a contract for a business client.
Use ONLY the excerpts below. Cite page tags like [p.4] for each point. If a risk area has
no supporting excerpt, write "Not found in excerpts" for it rather than guessing.

Return Markdown with exactly these sections:
## 1. Executive Summary
## 2. Overall Risk Level
(one of LOW / MEDIUM / HIGH, then one sentence why)
## 3. Risk Findings
(a table: Area | Finding | Risk (L/M/H) | Source)
## 4. Key Clauses
## 5. Recommendations

EXCERPTS:
{context}"""
    t0 = time.time()
    text = llm(prompt)
    level = re.search(r"\b(LOW|MEDIUM|HIGH)\b", text.split("## 3")[0].upper()) if "## 3" in text else None
    return {
        "document": idx.path.name,
        "pages": len(idx.pages),
        "chunks": len(idx.chunks),
        "evidence_chunks_used": len(evidence),
        "risk_level": level.group(1) if level else "UNPARSED",
        # Guard against truncated output: every required section must be present.
        "complete": all(f"## {n}." in text for n in range(1, 6)),
        "llm_model": llm_label(),
        "embed_model": idx.embed_model,
        "llm_seconds": round(time.time() - t0, 1),
        "report_markdown": text,
    }


def save_report(result: dict) -> Path:
    REPORT_DIR.mkdir(exist_ok=True)
    stem = Path(result["document"]).stem.replace(" ", "_")
    md = REPORT_DIR / f"{stem}_risk_report.md"
    header = (f"# Contract Risk Report: {result['document']}\n\n"
              f"- Generated: {datetime.now():%d %B %Y %H:%M}\n"
              f"- Pages: {result['pages']} | Chunks indexed: {result['chunks']} | "
              f"Evidence chunks sent to LLM: {result['evidence_chunks_used']}\n"
              f"- LLM: {result['llm_model']} | Embeddings: {result['embed_model']} | "
              f"LLM time: {result['llm_seconds']}s\n"
              f"- Parsed overall risk level: **{result['risk_level']}**\n"
              f"- All 5 sections present: {'yes' if result['complete'] else 'NO - output truncated, rerun'}\n"
              f"- Status: DRAFT, AI-generated, not legal advice; verify against the cited pages.\n\n")
    md.write_text(header + result["report_markdown"], encoding="utf-8")
    meta = {k: v for k, v in result.items() if k != "report_markdown"}
    (REPORT_DIR / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return md


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["report", "ask", "batch"])
    p.add_argument("file", nargs="?", type=Path)
    p.add_argument("question", nargs="?")
    a = p.parse_args()

    if a.command == "batch":
        files = sorted(f for f in BASE_DIR.iterdir() if f.suffix.lower() in (".pdf", ".docx"))
        for f in files:
            try:
                print(f"{f.name}: report saved to {save_report(risk_report(ContractIndex(f)))}")
            except Exception as exc:
                print(f"{f.name}: FAILED - {exc}")
        return
    if a.file is None:
        p.error("file is required")
    idx = ContractIndex(a.file)
    if a.command == "report":
        print(f"Saved: {save_report(risk_report(idx))}")
    else:
        if not a.question:
            p.error("ask needs a question")
        print(json.dumps(ask(idx, a.question), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
