import pytest

from rag_assistant import benchmark as b
from rag_assistant.core import Answer

FACTS = [{"entreprise": "Metro", "motifs": ["[Vv]entes", r"(?<!\d)22 006,7"]},
         {"entreprise": "CGI", "motifs": [r"94 000"], "documents": ["cgi_2025.pdf"]}]
GOOD = ("metro_2025.pdf", "Metro", "Ventes\n22\u00a0006,7 21 219,9")
WRONG_VALUE = ("metro_2024.pdf", "Metro", "Ventes 21 219,9")


def test_retrieval_scores_rank_hit_and_coverage():
    s = b.retrieval_scores(FACTS, [WRONG_VALUE, GOOD, WRONG_VALUE, WRONG_VALUE, ("cgi_2025.pdf", "CGI", "94 000 employés")])
    assert s["rang"] == 2 and s["rr"] == 0.5
    assert (s["hit@1"], s["hit@4"], s["hit@10"]) == (False, True, True)
    assert (s["couverture@4"], s["couverture@10"]) == (0.5, 1.0)


def test_wrong_company_wrong_period_or_beyond_rank_10_does_not_count():
    other = ("dollarama_2025.pdf", "Dollarama", GOOD[2])
    period = ("cgi_2023.pdf", "CGI", "94 000 employés")
    s = b.retrieval_scores(FACTS, [other, period] * 5 + [GOOD])
    assert s["rang"] is None and s["rr"] == 0 and not s["hit@10"] and s["couverture@10"] == 0


def test_every_answerable_question_has_accepted_forms():
    items = [b.json.loads(line) for line in b.QUESTIONS.read_text(encoding="utf-8").splitlines()]
    facts = b.json.loads(b.PROOFS.read_text(encoding="utf-8"))
    assert {it["id"] for it in items if it["sources"]} == set(facts)
    for f in (f for fs in facts.values() for f in fs):
        assert f["motifs"] and all(b.re.compile(m) for m in f["motifs"])


def _row(cat, answered, verdict=None, hit=True, ms=1000):
    r = {"categorie": cat, "a_repondu": answered, "latence_ms": ms}
    if cat != "sans réponse":
        r["recuperation"] = {"rr": float(hit)} | {f"{m}@{k}": hit for m in ("hit", "couverture") for k in b.KS}
    if verdict is not None:
        r["juge"] = {"fidele": verdict, "pertinente": True, "exacte": verdict}
    return r


def test_summary_counts_a_refusal_as_inexact_but_not_unfaithful():
    m = b.summarize([_row("fait simple", True, True), _row("fait simple", False, hit=False),
                     _row("sans réponse", False), _row("sans réponse", True, ms=9000)])
    assert m["fidelite"] == [1, 1] and m["exactitude"] == [1, 2] and m["refus_a_tort"] == [1, 2]
    assert m["abstention_correcte"] == [1, 2] and m["hit@4"] == [1, 2] and m["mrr@10"] == 0.5
    assert m["latence_moyenne_ms"] == 3000 and m["latence_p95_ms"] == 9000


def test_wilson_interval():
    lo, hi = b.wilson(8, 10)
    assert lo == pytest.approx(0.490, abs=1e-3) and hi == pytest.approx(0.943, abs=1e-3)


def test_judging_resumes_and_flags_unreadable_verdicts(tmp_path, monkeypatch):
    rows = [_row("fait simple", True) | {"id": "q1"}, _row("fait simple", True) | {"id": "q2"}]
    path = tmp_path / "r.json"
    b._save(path, {"config": "A", "questions": rows})
    calls, ok = [], {"fidele": True, "pertinente": True, "exacte": True}

    def fake(row):
        calls.append(row["id"])
        if calls == ["q1", "q2"]:
            raise b.json.JSONDecodeError("tronqué", "", 0)
        return ok

    monkeypatch.setattr(b, "judge", fake)
    monkeypatch.setattr(b, "_unload", lambda *_: None)
    b.judge_file(path)
    m = b.json.loads(path.read_text())["mesures"]
    assert m["verdicts_manquants"] == 1 and m["exactitude"] == [1, 2]
    b.judge_file(path)
    m = b.json.loads(path.read_text())["mesures"]
    assert calls == ["q1", "q2", "q2"] and m["verdicts_manquants"] == 0 and m["exactitude"] == [2, 2]


def test_interrupted_run_resumes_without_repeating_questions(tmp_path, monkeypatch):
    items = [{"id": f"q{i}", "categorie": "sans réponse", "question": f"Q{i}", "reponse": "", "sources": [],
              "statut": "validée"} for i in range(1, 5)]
    items[0] |= {"categorie": "fait simple", "sources": [{}]}
    (tmp_path / "q.jsonl").write_text("\n".join(b.json.dumps(i) for i in items), encoding="utf-8")
    monkeypatch.setattr(b, "QUESTIONS", tmp_path / "q.jsonl")
    monkeypatch.setattr(b, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(b, "build_vectorstore", lambda: None)
    monkeypatch.setattr(b, "build_llm", lambda: None)
    monkeypatch.setattr(b, "environment", lambda vs, mode: {"mode": mode})
    monkeypatch.setattr(b, "judge_file", lambda path: None)
    monkeypatch.setattr(b, "_load_facts", lambda items: ({"q1": FACTS}, {}))
    asked, crash = [], {"on": True}

    class Fake:
        def __init__(self, vs, llm, mode):
            self.mode = mode

        def ask(self, q):
            if crash["on"] and q == "Q3" and self.mode == "hybrid":
                raise KeyboardInterrupt
            asked.append((q, self.mode))
            return Answer(q, "x", False, [], True, 5, "m")

        def retrieve(self, q, k):
            return []

    monkeypatch.setattr(b, "Assistant", Fake)
    with pytest.raises(KeyboardInterrupt):
        b.run(["A", "B"])
    asked.clear()
    crash["on"] = False
    paths = b.run(["A", "B"])
    assert {q for q, _ in asked if q.startswith("Q")} == {"Q3", "Q4"}
    for p in paths:
        report = b.json.loads(p.read_text(encoding="utf-8"))
        assert [r["id"] for r in report["questions"]] == ["q1", "q2", "q3", "q4"] and report["reprises"] == 1
    assert not list((tmp_path / "results").glob(".partiel*"))
