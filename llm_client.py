"""
One chat() call, two backends, chosen by environment variable:

  LLM_PROVIDER=ollama  (default)  local model through Ollama, no internet, no key
  LLM_PROVIDER=groq               Groq free-tier API (OpenAI-compatible), needs GROQ_API_KEY

The cloud deployment uses Groq because a free-tier container has no GPU and too little
memory to run a 7B model. Local development keeps using Ollama, so nothing leaves the PC.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# Groq moved llama-3.3-70b-versatile to its Enterprise plan (Dec 2026); gpt-oss-120b is the
# strongest model on the free tier. Override with GROQ_MODEL.
DEFAULTS = {"ollama": "mistral", "groq": "openai/gpt-oss-120b"}


def provider() -> str:
    p = os.environ.get("LLM_PROVIDER", "ollama").strip().lower()
    if p not in DEFAULTS:
        raise ValueError(f"LLM_PROVIDER must be one of {sorted(DEFAULTS)}, got {p!r}")
    return p


def model_name() -> str:
    p = provider()
    env_var = "OLLAMA_MODEL" if p == "ollama" else "GROQ_MODEL"
    return os.environ.get(env_var, DEFAULTS[p])


def chat(prompt: str, temperature: float = 0.1) -> str:
    return _ollama(prompt, temperature) if provider() == "ollama" else _groq(prompt, temperature)


def _ollama(prompt: str, temperature: float) -> str:
    import ollama
    # Ollama's default context window is small; 20 evidence chunks (~4.5k tokens)
    # overflowed it and the report was silently cut off mid-table. Set it explicitly.
    options = {"temperature": temperature, "num_ctx": 16384}
    if os.environ.get("OLLAMA_NUM_GPU"):  # "0" = run on CPU, e.g. when the GPU runner crashes
        options["num_gpu"] = int(os.environ["OLLAMA_NUM_GPU"])
    try:
        resp = ollama.chat(model=model_name(), options=options,
                           messages=[{"role": "user", "content": prompt}])
    except Exception as exc:  # ResponseError, connection refused (server not running), ...
        raise RuntimeError(f"Ollama error: {str(exc)[:300]}") from None
    return resp["message"]["content"].strip()


def _groq(prompt: str, temperature: float, retries: int = 3) -> str:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("LLM_PROVIDER=groq but GROQ_API_KEY is not set")
    body = json.dumps({
        "model": model_name(),
        "temperature": temperature,
        "max_tokens": 4096,  # gpt-oss reasons before answering; leave room so the report is not cut
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(GROQ_URL, data=body, method="POST", headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "contract-intelligence-engine/1.0",
    })
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            # 429 = free-tier rate limit; back off and retry instead of failing the request.
            if e.code == 429 and attempt < retries - 1:
                time.sleep(float(e.headers.get("retry-after", 2 ** (attempt + 1))))
                continue
            detail = e.read().decode(errors="ignore")[:300]
            raise RuntimeError(f"Groq API error {e.code}: {detail}") from None
    raise RuntimeError("Groq API: retries exhausted")
