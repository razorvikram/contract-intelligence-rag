# Contract Intelligence & Legal Risk Analysis Engine

![CI](../../actions/workflows/ci.yml/badge.svg)

**Live demo:** https://razorvikram.github.io/contract-intelligence-rag/ (no sign-up; try the
bundled Google / Apple terms with one click, or upload your own contract).

[![Demo: page-cited answer with evidence passages, then a full risk report](docs/assets/demo.gif)](https://razorvikram.github.io/contract-intelligence-rag/)

The page loads instantly from GitHub Pages and calls the API on Azure Container Apps
([direct link](https://contract-intelligence.happymushroom-9aaba141.centralindia.azurecontainerapps.io)).
The API scales to zero on the free tier. The page wakes it in the background and shows a live
status, so visitors never face a blank, hanging page.

RAG system that reads a contract (PDF / DOCX), finds the clauses that matter, and produces a
cited risk report or answers questions. Runs fully local with Ollama, or as a Dockerised
FastAPI service on Azure with a free cloud LLM (Groq).

**Stack:** Python · Sentence-Transformers (served via ONNX Runtime) · FAISS · scikit-learn · FastAPI · Docker ·
MLflow · pytest · GitHub Actions · Azure Container Apps · Ollama / Groq (GPT-OSS 120B)

Live results (19 Dec 2026): a governing-law question on the Google ToS was answered correctly
with the p.16 citation in ~10 s; a full 5-section risk report on the Apple terms took ~8 s.
After the serving optimisations below, a question on a bundled sample is answered in ~1 s
when the API is warm.

### Serving optimisations (cold start)
| Change | Why |
|---|---|
| Embeddings on **ONNX Runtime** (fastembed) instead of PyTorch | The image no longer ships PyTorch; parity check: cosine similarity 1.000 against sentence-transformers, and the retrieval evaluation is unchanged (hit@5 0.90, MRR 0.769) |
| Embedding model and sample contracts **baked into the image**, and indexed in a background thread at startup | `/health` answers immediately; the first sample question pays no indexing cost |
| Static front end on **GitHub Pages** (CORS restricted to that origin) | The page appears instantly even while the API container is waking up |
| **Groq model fallback** (`gpt-oss-120b` → `gpt-oss-20b`) on a daily-quota 429 or a retired model | The free tier allows ~100 requests/day per model; one busy day no longer takes the demo down (unit-tested) |

## Pipeline
1. **Load**: PyMuPDF per page (keeps ligatures; pypdf broke "conflict" into "con ict"),
   python-docx for Word files including tables. Fully scanned PDFs are rejected with an OCR hint.
2. **Chunk**: sentence-aware chunks of ~900 chars with 150-char overlap, tagged with page
   number. The overlap carries across page breaks so clauses split over two pages stay whole.
3. **Embed**: `all-MiniLM-L6-v2` (384-dim), normalised, so FAISS inner product = cosine similarity.
4. **Retrieve**: vector search by default. TF-IDF keyword and hybrid (Reciprocal Rank Fusion)
   modes are kept and compared in the evaluation below.
5. **Generate**: grounded prompt (answer only from excerpts, cite pages, say "Not stated"
   when the answer is missing). Backend picked by `LLM_PROVIDER`: `ollama` (local) or `groq` (cloud).
6. **Risk report**: one retrieval per risk area (liability, indemnity, termination, payment,
   privacy, IP, changes to terms, disputes), then a 5-section report with a findings table
   and a completeness check.

## Retrieval evaluation (MLflow)
`eval/golden.json` holds 30 labelled questions over two public contracts (Apple Media Services
terms, Google Terms of Service India): 20 paraphrased the way users ask, 10 using exact legal
terms. `eval/run_eval.py` scores each retrieval mode and logs a run per mode to MLflow.

| Mode | Hit rate @5 | MRR @5 | Precision @5 |
|---|---|---|---|
| **Vector (default)** | **0.90** | **0.77** | **0.40** |
| Hybrid (vector + TF-IDF, RRF) | 0.80 | 0.72 | 0.37 |
| Keyword (TF-IDF) | 0.67 | 0.60 | 0.30 |

Hybrid retrieval was the original design. The evaluation showed it **lowered** the hit rate at
every keyword weight tried (0.2 to 1.0): on paraphrased questions the keyword ranking pushes
unrelated chunks into the top 5. Hybrid only ranked better on exact legal terms (MRR 0.90 vs
0.85) and still missed more, so vector became the default. The CI pipeline fails if the default
mode's hit rate drops below 0.85.

```
python eval/run_eval.py
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000
```

## Run

**Local, no key (Ollama):**
```
pip install -r requirements-dev.txt
ollama pull mistral                                   # or set OLLAMA_MODEL=gemma3:4b
uvicorn app:app --reload                              # http://127.0.0.1:8000
python contract_engine.py report Apple_contract.pdf   # CLI still works
python contract_engine.py ask google_terms_of_service_en_in.pdf "Which law governs disputes?"
```
If Ollama's GPU runner crashes, set `OLLAMA_NUM_GPU=0` to run the model on CPU.

**Docker (Groq free tier):**
```
cp .env.example .env      # paste a free key from https://console.groq.com/keys
docker compose up --build # http://localhost:8000
```

**API:**

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/` | | upload page |
| GET | `/health` | | status + configured LLM |
| POST | `/ask` | multipart `file`, `question` | answer + cited sources |
| POST | `/report` | multipart `file` | risk report (Markdown) + metadata |

Uploads are limited to 10 MB, processed in memory and not stored. Identical files reuse the
cached index (keyed by SHA-256) so follow-up questions skip re-embedding.

**Tests:** `pytest -q` (24 tests; the LLM is mocked, no key needed).

## CI/CD
GitHub Actions on every push: install with CPU-only torch → pytest → retrieval-evaluation gate
→ Docker build → container smoke test on `/health` → (on `main`) publish the image to GitHub
Container Registry. Azure Container Apps runs that image on its free monthly allowance; see
[DEPLOY_AZURE.md](DEPLOY_AZURE.md).

## Problems found and fixed
| Date | Problem | Symptom | Fix |
|---|---|---|---|
| 17 Dec 2026 | `k` larger than number of chunks | FAISS returns -1, `chunks[-1]` silently repeats the last chunk | `k = min(k, ntotal)`, drop -1 ids |
| 17 Dec 2026 | Ollama default context window | Apple report cut off mid-table | `num_ctx=16384` + check all 5 sections exist |
| 17 Dec 2026 | pypdf ligature loss | "California law will govern" clause not retrieved | PyMuPDF loader |
| 17 Dec 2026 | Fixed-size character chunks | clauses cut mid-sentence | sentence-aware chunking |
| 17 Dec 2026 | No citations | answers could not be verified | page tags in context, citations required |
| 19 Dec 2026 | Chunks stopped at page breaks | governing-law clause split over p.15/16; answered "Not stated" | overlap carried across pages (MRR 0.71 → 0.77) |
| 19 Dec 2026 | Hybrid retrieval assumed better | evaluation: hit@5 0.80 vs 0.90 for vector | vector default, hybrid kept as an option |
| 19 Dec 2026 | LLM backend errors | Ollama crash surfaced as HTTP 500 | wrapped as 502 with the reason |
| 19 Dec 2026 | Groq retired Llama 3.3 70B from the free tier | live `/ask` returned 502 `model_not_found` | default switched to `openai/gpt-oss-120b`, set via `GROQ_MODEL` without a rebuild |

*AI-generated drafts, not legal advice. Verify against the cited pages.*
