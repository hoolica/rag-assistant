import pytest
from langchain_core.documents import Document

from rag_assistant.core import Assistant, Indexer
from rag_assistant.keywords import KeywordIndex, fuse, tokenize

from .conftest import ExplodingLLM


def test_tokenize_ignores_case_and_accents():
    assert tokenize("Québecor, l'année 2025 : 5 675,3 $") == ["quebecor", "l", "annee", "2025", "5", "675", "3"]


def test_keyword_search_finds_the_exact_term(docs_dir, vectorstore):
    Indexer(vectorstore).ingest_dir(docs_dir)
    index = KeywordIndex(vectorstore)
    assert len(index.docs) == len(vectorstore.get()["ids"])
    assert index.search("lave-vaisselle garantie", 3)[0].metadata["source"] == "garantie_lave_vaisselle.md"
    assert index.search("zzzz", 3) == []


def test_fusion_rewards_documents_found_by_both_methods():
    a, b, c = (Document(id=i, page_content=i) for i in "abc")
    out = fuse([[a, b], [c, b]])
    assert [d.id for d, _ in out] == ["b", "a", "c"]  # b : deux fois 2ᵉ ; a et c à égalité, départagés par l'identifiant
    assert out[0][1] == pytest.approx(2 / 62) and out[1][1] == pytest.approx(1 / 61)


def test_hybrid_mode_is_selected_by_a_parameter(docs_dir, vectorstore):
    Indexer(vectorstore).ingest_dir(docs_dir)
    q = "Quelle est la garantie du lave-vaisselle ?"
    vector = Assistant(vectorstore, ExplodingLLM(responses=["x"]), min_relevance=0).retrieve(q, k=5)
    hybrid = Assistant(vectorstore, ExplodingLLM(responses=["x"]), min_relevance=0, mode="hybrid").retrieve(q, k=5)
    assert len(vector) == len(hybrid) == 5 and [s.ref for s in hybrid] == [1, 2, 3, 4, 5]
    assert hybrid[0].source == "garantie_lave_vaisselle.md"
    assert [s.score for s in hybrid] == sorted((s.score for s in hybrid), reverse=True)
    with pytest.raises(ValueError, match="SEARCH_MODE"):
        Assistant(vectorstore, ExplodingLLM(responses=["x"]), mode="magique")


def test_hybrid_mode_keeps_the_relevance_floor(docs_dir, vectorstore):
    Indexer(vectorstore).ingest_dir(docs_dir)
    a = Assistant(vectorstore, ExplodingLLM(responses=["x"]), min_relevance=1.1, mode="hybrid")
    assert not a.ask("Quelle est la garantie du lave-vaisselle ?").answered
