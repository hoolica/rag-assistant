"""Dessine la démonstration du README (docs/demo.svg) à partir d'une vraie session enregistrée dans docs/demo.txt.

  python scripts/make_demo.py
"""

import textwrap
from html import escape
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
W, LINE, TOP, COLS = 840, 20, 62, 96
TEXT, DIM, PROMPT = "#efefef", "#9c9c9c", "#0aac23"


def main() -> None:
    lines = (DOCS / "demo.txt").read_text(encoding="utf-8").strip("\n").splitlines()
    rows = [part for line in lines for part in textwrap.wrap(line, COLS, subsequent_indent="    ") or [""]]
    height = TOP + len(rows) * LINE + 8
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" role="img" aria-labelledby="t">',
           '<title id="t">Terminal session: questions asked in French, answers with their sources, and a refusal</title>',
           "<style>text{font:13.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;white-space:pre}</style>",
           f'<rect width="{W}" height="{height}" rx="10" fill="#191919"/>']
    out += [f'<circle cx="{22 + 20 * i}" cy="22" r="6" fill="#4a4a4a"/>' for i in range(3)]
    for i, line in enumerate(rows):
        if line:
            body = f'<tspan fill="{PROMPT}">$</tspan>{escape(line[1:])}' if line.startswith("$ ") else escape(line)
            color = DIM if line.startswith("  ") else TEXT  # sources et durée en retrait
            out.append(f'<text xml:space="preserve" x="20" y="{TOP + i * LINE}" fill="{color}">{body}</text>')
    (DOCS / "demo.svg").write_text("\n".join(out) + "\n</svg>\n", encoding="utf-8")
    print(f"docs/demo.svg ({len(rows)} lignes)")


if __name__ == "__main__":
    main()
