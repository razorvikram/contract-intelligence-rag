import pytest

import contract_engine as ce
import llm_client


def test_clean_rejoins_hyphenated_lines():
    assert ce.clean("termi-\nnation   clause") == "termination clause"


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} about the agreement." for i in range(200))
    chunks = ce.chunk_pages([(1, text)])
    assert len(chunks) > 3
    assert all(len(c.text) <= ce.CHUNK_CHARS * 1.5 for c in chunks)
    assert all(c.page == 1 for c in chunks)
    # neighbouring chunks share text (overlap), so a clause is never cut in half
    assert chunks[0].text[-40:].split()[-1] in chunks[1].text


def test_page_numbers_are_kept():
    chunks = ce.chunk_pages([(1, "Page one text."), (2, "Page two text.")])
    assert [c.page for c in chunks] == [1, 2]
    assert ce.cite(chunks[1]) == "p.2"
    assert ce.cite(ce.Chunk("x", None)) == "doc"


def test_clause_split_across_pages_stays_together():
    pages = [(15, "Some earlier text. California law will govern all"),
             (16, "disputes arising out of these terms. Courts of Santa Clara decide.")]
    chunks = ce.chunk_pages(pages)
    assert any("California law will govern all disputes" in c.text for c in chunks)


def test_unsupported_file_type(tmp_path):
    p = tmp_path / "file.xlsx"
    p.write_bytes(b"x")
    with pytest.raises(ValueError, match="Unsupported"):
        ce.load_document(p)


@pytest.mark.parametrize("question,expected", [
    ("Which courts handle disputes?", "chennai"),
    ("How much is the provider liable for at most?", "liability"),
    ("Who covers third-party claims?", "indemnify"),
])
@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_retrieval_finds_the_clause(sample_index, question, expected, mode):
    top = sample_index.retrieve(question, k=2, mode=mode)
    assert any(expected in c.text.lower() for c, _ in top)


def test_k_larger_than_index_does_not_repeat_chunks(sample_index):
    hits = sample_index.retrieve("payment", k=50)
    ids = [id(c) for c, _ in hits]
    assert len(ids) == len(set(ids)) == len(sample_index.chunks)


def test_bad_mode(sample_index):
    with pytest.raises(ValueError):
        sample_index.retrieve("x", mode="magic")


def test_ask_uses_only_excerpts(sample_index, monkeypatch):
    seen = {}

    def fake_llm(prompt):
        seen["prompt"] = prompt
        return "Disputes go to the courts of Chennai [doc]."

    monkeypatch.setattr(ce, "llm", fake_llm)
    out = ce.ask(sample_index, "Which courts handle disputes?")
    assert "Chennai" in out["answer"]
    assert out["sources"] and all("cite" in s for s in out["sources"])
    assert "Answer ONLY from the excerpts" in seen["prompt"]


def test_risk_report_parses_level_and_completeness(sample_index, monkeypatch):
    md = "\n".join(["## 1. Executive Summary", "ok", "## 2. Overall Risk Level", "MEDIUM because",
                    "## 3. Risk Findings", "| a |", "## 4. Key Clauses", "x", "## 5. Recommendations", "y"])
    monkeypatch.setattr(ce, "llm", lambda prompt: md)
    r = ce.risk_report(sample_index)
    assert r["risk_level"] == "MEDIUM"
    assert r["complete"] is True


def test_provider_selection(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    assert llm_client.model_name() == "llama-3.3-70b-versatile"
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm_client.chat("hi")
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ValueError):
        llm_client.provider()
