"""
Retrieval evaluation, tracked in MLflow.

Compares vector-only, keyword-only and hybrid (RRF) retrieval on eval/golden.json and logs
one MLflow run per mode with its parameters and metrics:
  hit_rate@k    share of questions with at least one relevant chunk in the top k
  mrr@k         mean reciprocal rank of the first relevant chunk
  precision@k   share of the top-k chunks that are relevant

No LLM is called, so it is free, deterministic and fast enough to run in CI.

  python eval/run_eval.py                 # logs to sqlite:///mlflow.db
  mlflow ui --backend-store-uri sqlite:///mlflow.db
  python eval/run_eval.py --min-hit 0.85  # exit 1 if the default mode's hit rate drops (CI gate)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import contract_engine as ce  # noqa: E402

MODES = ("vector", "keyword", "hybrid")


def is_relevant(chunk: ce.Chunk, terms: list[str]) -> bool:
    text = chunk.text.lower()
    return any(t.lower() in text for t in terms)


def evaluate(golden: dict, k: int) -> dict[str, dict]:
    results = {m: {"hits": 0, "rr": 0.0, "prec": 0.0, "n": 0, "misses": []} for m in MODES}
    index_seconds = 0.0
    for doc, questions in golden["documents"].items():
        t0 = time.time()
        idx = ce.ContractIndex(ROOT / doc)
        index_seconds += time.time() - t0
        for item in questions:
            for mode in MODES:
                hits = idx.retrieve(item["q"], k=k, mode=mode)
                flags = [is_relevant(c, item["relevant_if_contains"]) for c, _ in hits]
                r = results[mode]
                r["n"] += 1
                r["prec"] += sum(flags) / k
                if any(flags):
                    r["hits"] += 1
                    r["rr"] += 1.0 / (flags.index(True) + 1)
                else:
                    r["misses"].append(f"{doc}: {item['q']}")
    for r in results.values():
        n = r["n"]
        r["metrics"] = {f"hit_rate_at_{k}": r["hits"] / n, f"mrr_at_{k}": r["rr"] / n,
                        f"precision_at_{k}": r["prec"] / n}
    results["_index_seconds"] = index_seconds
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=ce.TOP_K)
    ap.add_argument("--golden", type=Path, default=ROOT / "eval" / "golden.json")
    ap.add_argument("--min-hit", type=float, default=None,
                    help="fail if the default retrieval mode's hit rate is below this (CI gate)")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()

    golden = json.loads(a.golden.read_text(encoding="utf-8"))
    res = evaluate(golden, a.k)

    print(f"{'mode':<8} " + "  ".join(f"{m:>14}" for m in res["hybrid"]["metrics"]))
    for mode in MODES:
        print(f"{mode:<8} " + "  ".join(f"{v:>14.3f}" for v in res[mode]["metrics"].values()))
    for mode in MODES:
        for miss in res[mode]["misses"]:
            print(f"  miss [{mode}] {miss}")

    if not a.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
        mlflow.set_experiment("contract-rag-retrieval")
        for mode in MODES:
            with mlflow.start_run(run_name=f"{mode}-k{a.k}"):
                mlflow.log_params({
                    "retrieval_mode": mode, "is_default": mode == ce.DEFAULT_MODE, "k": a.k, "chunk_chars": ce.CHUNK_CHARS,
                    "overlap_chars": ce.OVERLAP_CHARS,
                    "embed_model": os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2"),
                    "n_questions": res[mode]["n"], "n_documents": len(golden["documents"]),
                })
                mlflow.log_metrics(res[mode]["metrics"])
                mlflow.log_metric("index_seconds", res["_index_seconds"])
                mlflow.log_text("\n".join(res[mode]["misses"]) or "(none)", "misses.txt")
        print("Logged 3 runs to MLflow experiment 'contract-rag-retrieval'")

    default_hit = res[ce.DEFAULT_MODE]["metrics"][f"hit_rate_at_{a.k}"]
    if a.min_hit is not None and default_hit < a.min_hit:
        print(f"FAIL: {ce.DEFAULT_MODE} hit rate {default_hit:.3f} < {a.min_hit}")
        sys.exit(1)


if __name__ == "__main__":
    main()
