"""Cœur du RAG : indexation (ingestion) et réponse aux questions."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from . import config
from .keywords import KeywordIndex, fuse
from .loaders import add_headers, iter_files, load_file, read_labels, split
from .prompts import NO_ANSWER, PROMPT_VERSION, SYSTEM_PROMPT, USER_TEMPLATE
from .reranker import load_reranker


# --- Fabriques ----------------------------------------------------------------

class PrefixedEmbeddings(Embeddings):
    """Ajoute un préfixe de tâche avant chaque texte, différent pour les morceaux indexés et pour les
    questions (convention de nomic-embed-text). Le texte enregistré dans Chroma n'est pas modifié."""

    BATCH = 64

    def __init__(self, inner: Embeddings, query_prefix: str = "", doc_prefix: str = ""):
        self.inner = inner
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix

    @staticmethod
    def _with(prefix: str, text: str) -> str:
        return f"{prefix} {text}" if prefix else text

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Par lots : Ollama plante si on lui envoie d'un coup tous les morceaux d'un gros rapport (1 850).
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            batch = [self._with(self.doc_prefix, t) for t in texts[i : i + self.BATCH]]
            for attempt in range(1, 4):
                try:
                    out += self.inner.embed_documents(batch)
                    break
                except Exception:  # serveur en redémarrage : on patiente, puis on abandonne au 3e échec
                    if attempt == 3:
                        raise
                    time.sleep(5 * attempt)
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(self._with(self.query_prefix, text))


def build_embeddings() -> Embeddings:
    from langchain_ollama import OllamaEmbeddings

    base = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)
    if not (config.EMBED_QUERY_PREFIX or config.EMBED_DOC_PREFIX):
        return base
    return PrefixedEmbeddings(base, config.EMBED_QUERY_PREFIX, config.EMBED_DOC_PREFIX)


def build_llm() -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(model=config.LLM_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=0,
                      num_ctx=config.LLM_NUM_CTX)


def build_vectorstore(embeddings: Embeddings | None = None, persist_dir: Path | None = None):
    from langchain_chroma import Chroma

    vs = Chroma(
        collection_name=config.COLLECTION,
        embedding_function=embeddings or build_embeddings(),
        persist_directory=str(persist_dir or config.CHROMA_DIR),
        collection_configuration={"hnsw": {"space": "cosine"}},  # score de pertinence = 1 − distance cosinus
    )
    if config.EF_SEARCH:
        vs._collection.modify(configuration={"hnsw": {"ef_search": config.EF_SEARCH}})
    return vs


# --- Indexation -----------------------------------------------------------------

@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    chunks_written: int = 0


class Indexer:
    """Ingestion idempotente : un fichier inchangé n'est pas réindexé ; un fichier modifié
    remplace ses anciens morceaux ; un fichier supprimé du dossier est retiré de l'index."""

    def __init__(self, vectorstore):
        self.vs = vectorstore

    def _indexed(self) -> dict[str, tuple[str, list[str]]]:
        got = self.vs.get(include=["metadatas"])
        out: dict[str, tuple[str, list[str]]] = {}
        for id_, meta in zip(got["ids"], got["metadatas"]):
            src = meta.get("source", "?")
            out.setdefault(src, (meta.get("file_hash", ""), []))[1].append(id_)
        return out

    def ingest_dir(self, directory: Path) -> IngestReport:
        report = IngestReport()
        indexed = self._indexed()
        files = iter_files(directory)
        labels = read_labels(config.CORPUS_MANIFEST) if config.CORPUS_MANIFEST else {}
        for path in files:
            docs = load_file(path)
            new_hash = docs[0].metadata["file_hash"] if docs else ""
            old = indexed.get(path.name)
            if old and old[0] == new_hash:
                report.unchanged.append(path.name)
                continue
            if old:
                self.vs.delete(ids=old[1])
                report.updated.append(path.name)
            else:
                report.added.append(path.name)
            chunks = add_headers(split(docs), labels)
            if chunks:
                ids = [f"{path.name}:{new_hash}:{c.metadata['chunk']}" for c in chunks]
                self.vs.add_documents(chunks, ids=ids)
                report.chunks_written += len(chunks)
        present = {p.name for p in files}
        for src, (_, ids) in indexed.items():
            if src not in present:
                self.vs.delete(ids=ids)
                report.removed.append(src)
        return report


# --- Réponse aux questions -----------------------------------------------------

@dataclass
class Source:
    ref: int
    source: str
    section: str
    score: float
    excerpt: str
    page: int | None = None


@dataclass
class Answer:
    question: str
    answer: str
    answered: bool
    sources: list[Source]
    llm_called: bool
    latency_ms: int
    model: str
    prompt_version: str = PROMPT_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


SEARCH_MODES = ("vector", "hybrid", "vector+rerank", "hybrid+rerank")


class Assistant:
    def __init__(self, vectorstore, llm: BaseChatModel, top_k: int | None = None, min_relevance: float | None = None,
                 mode: str | None = None, reranker=None):
        self.vs = vectorstore
        self.llm = llm
        self.top_k = top_k or config.TOP_K
        self.min_relevance = config.MIN_RELEVANCE if min_relevance is None else min_relevance
        self.mode = mode or config.SEARCH_MODE
        if self.mode not in SEARCH_MODES:
            raise ValueError(f"SEARCH_MODE inconnu : {self.mode} (choix : {', '.join(SEARCH_MODES)})")
        # Construit une fois : après une nouvelle indexation, recréer l'Assistant.
        self.keywords = KeywordIndex(vectorstore) if self.mode.startswith("hybrid") else None
        self.reranker = (reranker or load_reranker(config.RERANKER_DIR)) if self.mode.endswith("+rerank") else None

    def retrieve(self, question: str, k: int | None = None) -> list[Source]:
        k = k or self.top_k
        # On examine toujours autant de candidats : les k premiers sont les mêmes quel que soit k.
        n = max(k, config.CANDIDATES)
        hits = self.vs.similarity_search_with_relevance_scores(question, k=n)
        kept = [(d, s) for d, s in hits if s >= self.min_relevance]
        if self.keywords and kept:  # rien au-dessus du plancher : on refuse, même si des mots courants concordent
            # Le score affiché devient celui de la fusion : il ordonne, mais ne se compare pas à un cosinus.
            kept = fuse([[d for d, _ in kept], self.keywords.search(question, n)])
        if self.reranker and kept:
            docs = [d for d, _ in kept]  # n candidats, ou jusqu'à 2 n en hybride (n par méthode)
            scores = self.reranker.score(question, [d.page_content for d in docs])
            kept = sorted(zip(docs, scores), key=lambda x: -x[1])  # tri stable : à égalité, l'ordre de la recherche
        return [
            Source(ref=i, source=d.metadata.get("source", "?"), section=d.metadata.get("section", ""),
                   score=round(float(s), 4), excerpt=d.page_content, page=d.metadata.get("page"))
            for i, (d, s) in enumerate(kept[:k], start=1)
        ]

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        model = getattr(self.llm, "model", type(self.llm).__name__)
        sources = self.retrieve(question)
        if not sources:
            # Garde-fou : rien de pertinent → on ne laisse pas le LLM improviser.
            return Answer(question, NO_ANSWER, False, [], False, int((time.perf_counter() - t0) * 1000), model)

        context = "\n\n".join(
            f"[{s.ref}] (source : {s.source}{' › ' + s.section if s.section else ''})\n{s.excerpt}" for s in sources
        )
        messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(USER_TEMPLATE.format(context=context, question=question))]
        text = str(self.llm.invoke(messages).content).strip()

        answered = NO_ANSWER.lower()[:40] not in text.lower()
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
        # On ne renvoie que les sources effectivement citées (ou toutes si le modèle n'a rien cité).
        shown = ([s for s in sources if s.ref in cited] or sources) if answered else []
        return Answer(question, text, answered, shown, True, int((time.perf_counter() - t0) * 1000), model)
