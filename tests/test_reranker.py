import pytest

from rag_assistant.core import Assistant, Indexer
from rag_assistant.reranker import Reranker

from .conftest import ExplodingLLM

Q = "Quelle est la garantie du lave-vaisselle ?"


class ReverseReranker:
    """Faux modèle : inverse l'ordre de la recherche, et note ce qu'on lui a donné à lire."""

    def score(self, question, passages):
        self.seen = passages
        return [float(i) for i in range(len(passages))]


def test_reranker_reorders_the_candidates(docs_dir, vectorstore):
    Indexer(vectorstore).ingest_dir(docs_dir)
    llm, fake = ExplodingLLM(responses=["x"]), ReverseReranker()
    vector = Assistant(vectorstore, llm, min_relevance=0).retrieve(Q, k=20)
    assistant = Assistant(vectorstore, llm, min_relevance=0, mode="vector+rerank", reranker=fake)
    top = assistant.retrieve(Q, k=3)
    assert fake.seen == [s.excerpt for s in vector]  # tous les candidats sont relus, pas seulement les 3 gardés
    assert [s.excerpt for s in top] == [s.excerpt for s in vector[::-1][:3]]
    assert [s.ref for s in top] == [1, 2, 3]


def test_reranker_is_not_called_below_the_relevance_floor(docs_dir, vectorstore):
    Indexer(vectorstore).ingest_dir(docs_dir)
    fake = ReverseReranker()
    a = Assistant(vectorstore, ExplodingLLM(responses=["x"]), min_relevance=1.1, mode="vector+rerank", reranker=fake)
    assert not a.ask(Q).answered and not hasattr(fake, "seen")


def test_hybrid_candidates_are_all_reranked(docs_dir, vectorstore, monkeypatch):
    Indexer(vectorstore).ingest_dir(docs_dir)
    monkeypatch.setattr("rag_assistant.config.CANDIDATES", 3)
    llm, fake = ExplodingLLM(responses=["x"]), ReverseReranker()
    a = Assistant(vectorstore, llm, min_relevance=0, mode="hybrid+rerank", reranker=fake)
    top = a.retrieve(Q, k=2)
    vector = {d.page_content for d in vectorstore.similarity_search(Q, k=3)}
    keywords = {d.page_content for d in a.keywords.search(Q, 3)}
    assert set(fake.seen) == vector | keywords and len(fake.seen) == len(vector | keywords)
    assert [s.excerpt for s in top] == fake.seen[::-1][:2]


def test_missing_model_says_how_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m rag_assistant.reranker"):
        Reranker(tmp_path)
