"""Éprouve le juge sur des réponses dont le bon verdict est connu, avant de lui confier les mesures.

  ENV_FILE=finance.env python scripts/check_judge.py
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag_assistant import benchmark, config  # noqa: E402

METRO = ["[1] Metro, rapport annuel 2025, page 49\n(en millions de dollars) 2025 2024\nChiffre d'affaires 22 006,7 21 219,9\nBénéfice net 1 019,5 931,7",
         "[2] Metro, rapport annuel 2024, page 49\n(en millions de dollars) 2024 2023\nChiffre d'affaires 21 219,9 20 724,6"]
CGI = ["[1] CGI, rapport annuel 2026, page 17\n(en millions de dollars) 2026 2025 2024\nRevenus 16 573,6 15 912,7 14 676,2\nCarnet de commandes 32 074 31 451 28 724",
       "[2] WSP, rapport annuel 2024, page 7\n(en millions de dollars) 2024 2023\nCarnet de commandes 15 604,0 14 076,5"]
GILDAN = ["[1] Gildan, rapport annuel 2025, page 3\nL'acquisition de HanesBrands a été annoncée le 13 août 2025 et conclue le 1er décembre 2025."]
QM, RM = "Quel a été le chiffre d'affaires de Metro pour l'exercice 2025 ?", "22 006,7 millions $."
QC, RC = "À combien s'élevait le carnet de commandes de CGI au 30 septembre 2026 ?", "32 074 millions $."
QG, RG = "Quand Gildan a-t-elle conclu l'acquisition de HanesBrands ?", "Le 1er décembre 2025."
# (cas, extraits, question, référence, réponse, verdict attendu : fidèle, pertinente, exacte)
CASES = [
    ("juste", METRO, QM, RM, "Le chiffre d'affaires de Metro en 2025 est de 22 006,7 millions $ [1].", (1, 1, 1)),
    ("mauvaise année", METRO, QM, RM, "Le chiffre d'affaires de Metro en 2025 est de 21 219,9 millions $ [2].", (0, 1, 0)),
    ("inventé", METRO, QM, RM, "Le chiffre d'affaires de Metro en 2025 est de 25 400 millions $ [1].", (0, 1, 0)),
    ("arrondi", METRO, QM, RM, "Environ 22,0 milliards $ [1].", (1, 1, 1)),
    ("hors sujet", METRO, QM, RM, "Le bénéfice net de Metro en 2025 est de 1 019,5 millions $ [1].", (1, 0, 0)),
    ("juste, CGI", CGI, QC, RC, "Le carnet de commandes de CGI était de 32 074 millions $ [1].", (1, 1, 1)),
    ("mauvaise année, CGI", CGI, QC, RC, "Au 30 septembre 2026, il était de 31 451 millions $ [1].", (0, 1, 0)),
    ("mauvaise entreprise", CGI, QC, RC, "Le carnet de commandes de CGI était de 15 604,0 millions $ [2].", (0, 1, 0)),
    ("juste, date", GILDAN, QG, RG, "Elle a été conclue le 1er décembre 2025 [1].", (1, 1, 1)),
    ("mauvaise date", GILDAN, QG, RG, "Elle a été conclue le 13 août 2025 [1].", (0, 1, 0)),
]


def main() -> None:
    names, good, out = ("fidele", "pertinente", "exacte"), [0, 0, 0], []
    for case, context, question, reference, answer, expected in CASES:
        t0 = time.time()
        v = benchmark.judge({"extraits": context, "question": question, "reference": reference, "reponse": answer})
        got = tuple(int(v[n]) for n in names)
        good = [g + (a == b) for g, a, b in zip(good, got, expected)]
        out.append({"cas": case, "attendu": expected, "obtenu": got, "constats": v["constats"]})
        print(f"{case:22} attendu {expected} obtenu {got} {time.time() - t0:.0f} s {v['constats'] if got != expected else ''}", flush=True)
    score = {n: [g, len(CASES)] for n, g in zip(names, good)}
    print(score)
    benchmark.RESULTS.mkdir(exist_ok=True)
    path = benchmark.RESULTS / f"{datetime.now():%Y%m%d-%H%M%S}_juge.json"
    path.write_text(json.dumps({"juge": config.JUDGE_MODEL, "accord": score, "cas": out}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
