"""Télécharge le corpus financier décrit dans eval/corpus_finance.csv.

Les PDF appartiennent aux entreprises : on publie leurs liens et leurs empreintes, jamais les fichiers.
Usage : python scripts/fetch_corpus.py [dossier]   (par défaut : ~/rag-corpus/finance)

Au premier passage, l'empreinte et le nombre de pages sont ajoutés au CSV. Ensuite, un fichier
dont l'empreinte a changé est signalé : les résultats ne seraient plus comparables.
"""

import csv
import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pypdfium2

MANIFEST = Path(__file__).resolve().parents[1] / "eval" / "corpus_finance.csv"


def fetch(row: dict, out: Path) -> str:
    path = out / row["fichier"]
    if not path.exists():
        tmp = path.with_suffix(".part")
        r = subprocess.run(["curl", "-fsSL", "--retry", "1", "-m", "150", "-o", str(tmp), row["url"]],
                           capture_output=True, text=True)
        if r.returncode or not tmp.read_bytes().startswith(b"%PDF"):
            tmp.unlink(missing_ok=True)
            return "ÉCHEC " + (r.stderr.strip()[-80:] or "ce n'est pas un PDF")
        tmp.rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if row["sha256"] and row["sha256"] != digest:
        return "EMPREINTE DIFFÉRENTE"
    if not row["sha256"]:
        row["pages"] = len(pypdfium2.PdfDocument(path))
        row["sha256"] = digest
    return "ok"


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "rag-corpus" / "finance").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with ThreadPoolExecutor(4) as pool:
        states = list(pool.map(lambda r: fetch(r, out), rows))
    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    bad = [(r["fichier"], s) for r, s in zip(rows, states) if s != "ok"]
    for name, state in bad:
        print(name, state)
    print(f"{len(rows) - len(bad)}/{len(rows)} documents dans {out}")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
