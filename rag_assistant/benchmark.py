"""Banc d'essai sur les rapports d'entreprise : mesure une configuration de recherche sur eval/questions.jsonl.

  ENV_FILE=finance.env python -m rag_assistant.benchmark run        # recherche + réponses + juge
  ENV_FILE=finance.env python -m rag_assistant.benchmark table      # results/comparison.md

Mesures
- Récupération : hit@k (au moins un bon passage dans les k premiers), couverture@k (part des sources
  nécessaires retrouvées, utile pour les questions multi-documents) et MRR@10. Un passage est bon si son texte
  contient la réponse, pour la bonne entreprise : eval/preuves.json donne les formes acceptées de chaque information.
- Génération : un LLM juge local note la fidélité aux extraits, la pertinence et l'exactitude.
- Abstention : refus corrects sur les questions sans réponse, refus à tort sur les autres.
- Latence : recherche + réponse, moyenne et p95, après une question de chauffe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import statistics
import subprocess
import sys
import urllib.request
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from . import config
from .core import Assistant, build_llm, build_vectorstore
from .loaders import read_manifest
from .prompts import PROMPT_VERSION
from .reranker import MODEL as RERANKER, file_hash

QUESTIONS = config.ROOT / "eval" / "questions.jsonl"
PROOFS = config.ROOT / "eval" / "preuves.json"
RESULTS = config.ROOT / "results"
KS = (1, 4, 10)
CONFIGS = {"A": ("vector", "Vecteurs seuls"), "B": ("hybrid", "Hybride (vecteurs + BM25)"),
           "C": ("vector+rerank", "Vecteurs + reranker"), "D": ("hybrid+rerank", "Hybride + reranker")}


# --- Récupération -------------------------------------------------------------

def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'"))


def found_facts(facts: list[dict], source: str, company: str, text: str) -> list[int]:
    """Numéros des informations nécessaires que contient ce passage."""
    text = _normalize(text)
    return [i for i, f in enumerate(facts)
            if f["entreprise"] == company and source in f.get("documents", [source])
            and all(re.search(m, text) for m in f["motifs"])]


def retrieval_scores(facts: list[dict], ranked: list[tuple[str, str, str]]) -> dict:
    """ranked : (document, entreprise, texte) des passages, du meilleur au moins bon."""
    found = [found_facts(facts, *p) for p in ranked[:10]]
    rank = next((i for i, f in enumerate(found, start=1) if f), None)
    out = {"rang": rank, "rr": 1 / rank if rank else 0.0, "informations_trouvees": found}
    for k in KS:
        out[f"hit@{k}"] = any(found[:k])
        out[f"couverture@{k}"] = len({i for f in found[:k] for i in f}) / len(facts)
    return out


def _load_facts(items: list[dict]) -> tuple[dict, dict]:
    facts = json.loads(PROOFS.read_text(encoding="utf-8"))
    missing = [it["id"] for it in items if it["sources"] and it["id"] not in facts]
    if missing:
        raise SystemExit(f"Aucune forme acceptée dans {PROOFS.name} pour : {missing}")
    return facts, {row["fichier"]: row["entreprise"] for row in read_manifest(config.CORPUS_MANIFEST)}


def rescore_file(path: Path) -> Path:
    """Recalcule la récupération d'une mesure passée, sans refaire les réponses. L'original n'est pas modifié."""
    report = json.loads(path.read_text(encoding="utf-8"))
    items = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    facts, companies = _load_facts(items)
    assistant = Assistant(build_vectorstore(), None, mode=CONFIGS[report["config"]][0])
    for r in report["questions"]:
        if "recuperation" not in r:
            continue
        top = assistant.retrieve(r["question"], k=max(KS))
        if [(p["document"], p["page"]) for p in r["passages"]] != [(s.source, s.page) for s in top]:
            raise SystemExit(f"{r['id']} : la recherche ne redonne pas les mêmes passages, recalcul impossible.")
        r["recuperation"] = retrieval_scores(facts[r["id"]], [(s.source, companies[s.source], s.excerpt) for s in top])
    report |= {"recalcule_depuis": path.name, "recalcule_le": datetime.now().isoformat(timespec="seconds"),
               "preuves_sha256": _sha(PROOFS), "mesures": summarize(report["questions"])}
    out = path.with_name(f"{datetime.now():%Y%m%d-%H%M%S}_{report['config']}.json")
    _save(out, report)
    return out


# --- Juge -----------------------------------------------------------------------

FAITHFUL = """Tu vérifies si une réponse est fidèle à des extraits de rapports d'entreprise.
Dans un tableau, les chiffres d'une ligne suivent l'ordre des années ou des périodes de l'en-tête.

EXTRAITS :
{context}

QUESTION : {question}
RÉPONSE À VÉRIFIER : {answer}

Procède dans l'ordre :
1. affirmation : ce que la réponse affirme (entreprise, période, valeur).
2. preuve : recopie le passage des extraits sur cette entreprise et cette période, avec la valeur qu'il donne.
   Écris « aucune » s'il n'y en a pas.
3. fidele : true seulement si la valeur de la réponse est celle de la preuve, pour la même entreprise et la même période.
   Un arrondi ou un calcul juste est accepté. Une valeur d'une autre année est infidèle.
   Ne juge pas si la réponse traite bien la question : ce n'est pas demandé ici."""

CORRECT = """Tu compares la réponse d'un assistant à la réponse de référence, qui est la bonne.

QUESTION : {question}
RÉFÉRENCE : {reference}
RÉPONSE DE L'ASSISTANT : {answer}

Procède dans l'ordre :
1. comparaison : compare en une phrase les valeurs essentielles des deux réponses.
2. pertinente : true si la réponse porte sur le sujet demandé, MÊME si sa valeur est fausse.
   false si elle parle d'autre chose que ce qui est demandé.
3. exacte : true si elle donne les mêmes informations essentielles que la référence. Un arrondi correct ou une autre
   unité est accepté (7 255 754 milliers = 7 255,8 millions = environ 7,3 milliards).
   false si une valeur essentielle est différente, manquante ou d'une autre période."""


def _ask_judge(prompt: str, notes: list[str], verdicts: list[str]) -> dict:
    # Le juge écrit ses constats avant son verdict : l'ordre des champs est imposé.
    schema = {"type": "object", "required": [*notes, *verdicts],
              "properties": {n: {"type": "string"} for n in notes} | {v: {"type": "boolean"} for v in verdicts}}
    body = {"model": config.JUDGE_MODEL, "prompt": prompt, "stream": False, "format": schema,
            "options": {"temperature": 0, "seed": 0, "num_ctx": config.LLM_NUM_CTX, "num_predict": 1500}}  # 600 coupait une preuve trop longue
    req = urllib.request.Request(f"{config.OLLAMA_BASE_URL}/api/generate", json.dumps(body).encode())
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(json.load(r)["response"])


def judge(row: dict) -> dict:
    a = _ask_judge(FAITHFUL.format(context="\n\n".join(row["extraits"]), question=row["question"],
                                   answer=row["reponse"]), ["affirmation", "preuve"], ["fidele"])
    b = _ask_judge(CORRECT.format(question=row["question"], reference=row["reference"], answer=row["reponse"]),
                   ["comparaison"], ["pertinente", "exacte"])
    return {"fidele": a["fidele"], "pertinente": b["pertinente"], "exacte": b["exacte"],
            "constats": [a["affirmation"], a["preuve"], b["comparaison"]]}


# --- Exécution --------------------------------------------------------------------

def _p95(xs: list[int]) -> int:
    return sorted(xs)[math.ceil(0.95 * len(xs)) - 1]


def summarize(rows: list[dict]) -> dict:
    """Tout est donné en [succès, total] pour que chaque pourcentage puisse être refait à la main."""
    pos = [r for r in rows if r["categorie"] != "sans réponse"]
    neg = [r for r in rows if r["categorie"] == "sans réponse"]
    judged = [r for r in pos if r.get("juge")]
    count = lambda rs, f: [sum(bool(f(r)) for r in rs), len(rs)]  # noqa: E731
    lat = [r["latence_ms"] for r in rows]
    out = {f"hit@{k}": count(pos, lambda r, k=k: r["recuperation"][f"hit@{k}"]) for k in KS}
    out |= {f"couverture@{k}": round(statistics.mean(r["recuperation"][f"couverture@{k}"] for r in pos), 4) for k in KS}
    out["mrr@10"] = round(statistics.mean(r["recuperation"]["rr"] for r in pos), 4)
    out["abstention_correcte"] = count(neg, lambda r: not r["a_repondu"])
    out["refus_a_tort"] = count(pos, lambda r: not r["a_repondu"])
    if judged:
        # Fidélité : sur les réponses données. Pertinence et exactitude : sur les 40 questions (un refus compte comme un échec).
        out["fidelite"] = count(judged, lambda r: r["juge"]["fidele"])
        out["pertinence"] = count(pos, lambda r: r.get("juge") and r["juge"]["pertinente"])
        out["exactitude"] = count(pos, lambda r: r.get("juge") and r["juge"]["exacte"])
        out["verdicts_manquants"] = sum(r["a_repondu"] and not r.get("juge") for r in pos)
    out["latence_moyenne_ms"] = round(statistics.mean(lat))
    out["latence_p95_ms"] = _p95(lat)
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _ollama(path: str) -> dict:
    with urllib.request.urlopen(config.OLLAMA_BASE_URL + path, timeout=30) as r:
        return json.load(r)


def environment(vectorstore, mode: str) -> dict:
    digests = {m["name"]: m["digest"][:12] for m in _ollama("/api/tags")["models"]}
    tag = lambda m: m if ":" in m else f"{m}:latest"  # noqa: E731
    git = lambda *a: subprocess.run(["git", *a], cwd=config.ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    reranker = {"reranker": {"nom": RERANKER, "empreinte": file_hash(config.RERANKER_DIR / "model.onnx")[:12]}} \
        if mode.endswith("+rerank") else {}
    return {
        "modeles": {role: {"nom": m, "empreinte": digests.get(tag(m))} for role, m in
                    {"llm": config.LLM_MODEL, "plongements": config.EMBED_MODEL, "juge": config.JUDGE_MODEL}.items()} | reranker,
        "configuration": {"mode": mode, "top_k": config.TOP_K, "candidats": config.CANDIDATES,
                          "chunk_size": config.CHUNK_SIZE, "chunk_overlap": config.CHUNK_OVERLAP,
                          "min_relevance": config.MIN_RELEVANCE, "ef_search": config.EF_SEARCH or 100, "temperature": 0, "num_ctx": config.LLM_NUM_CTX,
                          "prompt": PROMPT_VERSION},
        "index": {"morceaux": vectorstore._collection.count()},
        "questions_sha256": _sha(QUESTIONS),
        "preuves_sha256": _sha(PROOFS),
        "versions": {"python": platform.python_version(), "ollama": _ollama("/api/version")["version"],
                     **{p: version(p) for p in ("langchain-core", "langchain-chroma", "langchain-ollama", "chromadb", "rank-bm25",
                                             "onnxruntime", "tokenizers")}},
        "commit": git("rev-parse", "--short", "HEAD"),
        "code_modifie": bool(git("status", "--porcelain", "--", "rag_assistant", "finance.env", "eval")),
    }


def run(letters: list[str]) -> list[Path]:
    items = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    if any(it["statut"] != "validée" for it in items):
        raise SystemExit("Des questions ne sont pas validées : les relire dans eval/questions.jsonl d'abord.")
    facts, companies = _load_facts(items)
    vs, llm = build_vectorstore(), build_llm()
    assistants = {c: Assistant(vs, llm, mode=CONFIGS[c][0]) for c in letters}
    # Chaque réponse est écrite aussitôt : une mesure interrompue reprend où elle s'est arrêtée. Le nom du
    # brouillon dépend du code, des réglages et des questions : s'ils changent, on repart de zéro.
    envs = {c: environment(vs, CONFIGS[c][0]) for c in letters}
    draft = RESULTS / f".partiel-{hashlib.sha256(json.dumps(envs, sort_keys=True).encode()).hexdigest()[:12]}.jsonl"
    RESULTS.mkdir(exist_ok=True)
    rows, resumed = _read_draft(draft, letters)
    for a in assistants.values():
        a.ask("De quoi parlent ces rapports ?")  # chauffe : chargement des modèles, hors mesure
    # Configurations entrelacées, question par question : la charge de la machine les touche toutes pareil.
    for n, it in enumerate(items):
        if all(it["id"] in rows[c] for c in letters):
            continue
        for c in letters[n % len(letters):] + letters[:n % len(letters)]:
            ans = assistants[c].ask(it["question"])
            top = assistants[c].retrieve(it["question"], k=max(KS))
            row = {"id": it["id"], "categorie": it["categorie"], "question": it["question"], "reference": it["reponse"],
                   "reponse": ans.answer, "a_repondu": ans.answered, "latence_ms": ans.latency_ms,
                   "passages": [{"document": s.source, "page": s.page, "score": s.score} for s in top],
                   "extraits": [s.excerpt for s in top[:config.TOP_K]]}
            if it["sources"]:
                row["recuperation"] = retrieval_scores(
                    facts[it["id"]], [(s.source, companies[s.source], s.excerpt) for s in top])
            rows[c][it["id"]] = row
        with draft.open("a", encoding="utf-8") as f:  # la question entière, pour garder les configurations comparables
            f.write(json.dumps({c: rows[c][it["id"]] for c in letters}, ensure_ascii=False) + "\n")
        print(f"\r{n + 1}/{len(items)} questions", end="", flush=True)
    print()
    paths = []
    stamp = datetime.now()
    # Le juge passe à la fin : deux gros modèles en mémoire en même temps fausseraient les latences.
    for c in letters:
        report = {"date": stamp.isoformat(timespec="seconds"), "config": c, "description": CONFIGS[c][1],
                  **envs[c], "reprises": resumed, "mesures": summarize(list(rows[c].values())),
                  "questions": list(rows[c].values())}
        path = RESULTS / f"{stamp:%Y%m%d-%H%M%S}_{c}.json"
        _save(path, report)  # avant le juge : s'il plante, les réponses et les latences sont conservées
        paths.append(path)
    draft.unlink()
    for path in paths:
        judge_file(path)
    return paths


def _read_draft(draft: Path, letters: list[str]) -> tuple[dict[str, dict[str, dict]], int]:
    """Réponses déjà obtenues (config → question → ligne) et nombre de reprises, noté dans les résultats."""
    rows: dict[str, dict[str, dict]] = {c: {} for c in letters}
    if not draft.exists():
        return rows, 0
    resumed = 1
    for line in draft.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:  # ligne coupée par un arrêt brutal : la question sera refaite
            continue
        if "reprise" in entry:
            resumed += 1
            continue
        for c in letters:
            rows[c][entry[c]["id"]] = entry[c]
    with draft.open("a", encoding="utf-8") as f:
        f.write('\n{"reprise": true}\n')
    return rows, resumed


def _save(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _unload(*models: str) -> None:
    """Libère la mémoire : avec 8 Go, le juge ne se charge pas si les autres modèles y sont encore."""
    for m in models:
        body = json.dumps({"model": m, "keep_alive": 0}).encode()
        route = "embed" if m == config.EMBED_MODEL else "generate"
        with urllib.request.urlopen(urllib.request.Request(f"{config.OLLAMA_BASE_URL}/api/{route}", body), timeout=60):
            pass


def judge_file(path: Path) -> None:
    """Note les réponses d'un fichier de résultats. Relançable : ne reprend que ce qui n'est pas encore noté."""
    report = json.loads(path.read_text(encoding="utf-8"))
    _unload(config.LLM_MODEL, config.EMBED_MODEL)
    for r in report["questions"]:
        if r["a_repondu"] and r["categorie"] != "sans réponse" and not r.get("juge"):
            try:
                r["juge"] = judge(r)
                r.pop("juge_erreur", None)
            except (json.JSONDecodeError, KeyError) as e:  # verdict illisible : signalé, jamais deviné
                r["juge_erreur"] = str(e)
            _save(path, report)
    report["mesures"] = summarize(report["questions"])
    _save(path, report)
    print(f"{report['config']} : {path}")


# --- Tableau ------------------------------------------------------------------------

def wilson(ok: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance à 95 % d'une proportion (Wilson), fiable même sur de petits échantillons."""
    p, d = ok / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


# Le tableau est en anglais, comme le README.
HEADERS = {"A": "Vectors only", "B": "Hybrid (vectors + BM25)", "C": "Vectors + reranker", "D": "Hybrid + reranker"}
ROWS = [("hit@1", "Retrieval, hit@1"), ("hit@4", "Retrieval, hit@4"), ("hit@10", "Retrieval, hit@10"),
        ("couverture@4", "Source coverage@4"), ("mrr@10", "MRR@10"), ("fidelite", "Faithfulness to excerpts (judge)"),
        ("pertinence", "Relevance (judge)"), ("exactitude", "Correctness (judge)"),
        ("abstention_correcte", "Correct refusals"), ("refus_a_tort", "Wrong refusals")]
# Les latences restent dans les fichiers JSON : mesurées à des moments différents, elles ne se comparent pas.


def _cell(key: str, v) -> str:
    if v is None:
        return "–"
    if isinstance(v, list):
        lo, hi = wilson(*v)
        return f"{100 * v[0] / v[1]:.1f}% ({v[0]}/{v[1]}) [{100 * lo:.0f}–{100 * hi:.0f}]"
    return f"{100 * v:.1f}%" if key.startswith("couverture") else f"{v:.3f}"


def latest_results() -> dict[str, tuple[str, dict]]:
    """Configuration → (nom du fichier, résultats), en gardant le fichier le plus récent de chacune."""
    latest = {}
    for p in sorted(RESULTS.glob("*_[A-D].json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        latest[r["config"]] = (p.name, r)
    return latest


def table() -> str:
    latest = latest_results()
    cs = sorted(latest)
    lines = ["| Metric | " + " | ".join(f"{c}. {HEADERS[c]}" for c in cs) + " |", "|---" * (len(cs) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(_cell(k, latest[c][1]["mesures"].get(k)) for c in cs) + " |" for k, name in ROWS]
    lines += ["", "In brackets: 95% confidence interval. Sources: "
              + ", ".join(f"`results/{latest[c][0]}`" for c in cs) + "."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rag_assistant.benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("configs", nargs="*", help="A, B, C, D (toutes par défaut)")
    j = sub.add_parser("judge", help="reprendre la notation d'un fichier de résultats")
    j.add_argument("fichier", type=Path)
    q = sub.add_parser("rescore", help="recalculer la récupération d'un fichier, dans un nouveau fichier")
    q.add_argument("fichier", type=Path)
    sub.add_parser("table")
    args = p.parse_args(argv)
    if args.cmd == "run":
        run(args.configs or list(CONFIGS))
    elif args.cmd == "judge":
        judge_file(args.fichier)
    elif args.cmd == "rescore":
        print(rescore_file(args.fichier))
    text = table()
    (RESULTS / "comparison.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
