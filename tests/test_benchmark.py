import pytest

from rag_assistant import benchmark as b

ITEM = {"sources": [
    {"document": "a.pdf", "page": 3, "autres_pages": [{"document": "a.pdf", "page": 9}]},
    {"document": "b.pdf", "page": 5, "autres_pages": []}]}


def test_retrieval_scores_rank_hit_and_coverage():
    s = b.retrieval_scores(ITEM, [("x.pdf", 1), ("a.pdf", 9), ("a.pdf", 4), ("x.pdf", 2), ("b.pdf", 5)])
    assert s["rang"] == 2 and s["rr"] == 0.5
    assert (s["hit@1"], s["hit@4"], s["hit@10"]) == (False, True, True)
    assert (s["couverture@4"], s["couverture@10"]) == (0.5, 1.0)


def test_wrong_page_or_beyond_rank_10_does_not_count():
    s = b.retrieval_scores(ITEM, [("a.pdf", 4)] * 10 + [("a.pdf", 3)])
    assert s["rang"] is None and s["rr"] == 0 and not s["hit@10"]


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
