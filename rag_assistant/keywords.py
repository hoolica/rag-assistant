"""Recherche par mots-clés (BM25) et fusion de classements, pour le mode hybride."""

from __future__ import annotations

import re
import unicodedata

from langchain_core.documents import Document


def tokenize(text: str) -> list[str]:
    """Minuscules, sans accents : « Québecor » et « quebecor » sont le même mot."""
    text = unicodedata.normalize("NFKD", text.lower())
    return re.findall(r"\w+", "".join(c for c in text if not unicodedata.combining(c)))


class KeywordIndex:
    """Index BM25 construit en mémoire à partir des morceaux déjà présents dans Chroma."""

    PAGE = 5000  # SQLite limite la taille d'une lecture

    def __init__(self, vectorstore):
        from rank_bm25 import BM25Okapi

        self.docs: list[Document] = []
        while True:
            got = vectorstore.get(limit=self.PAGE, offset=len(self.docs), include=["documents", "metadatas"])
            self.docs += [Document(id=i, page_content=t, metadata=m)
                          for i, t, m in zip(got["ids"], got["documents"], got["metadatas"])]
            if len(got["ids"]) < self.PAGE:
                break
        self.docs.sort(key=lambda d: d.id)  # ordre fixe : à score égal, le classement ne change pas
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs]) if self.docs else None

    def search(self, question: str, k: int) -> list[Document]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(question))
        best = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return [self.docs[i] for i in best if scores[i] > 0]


def fuse(rankings: list[list[Document]], k: int = 60) -> list[tuple[Document, float]]:
    """Fusion par rangs réciproques (RRF) : chaque classement donne 1 / (k + rang) à ses documents.
    On additionne des rangs, pas des scores : cosinus et BM25 ne sont pas sur la même échelle."""
    docs: dict[str, Document] = {}
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, d in enumerate(ranking, start=1):
            docs.setdefault(d.id, d)
            scores[d.id] = scores.get(d.id, 0.0) + 1 / (k + rank)
    return [(docs[i], scores[i]) for i in sorted(scores, key=lambda i: (-scores[i], i))]
