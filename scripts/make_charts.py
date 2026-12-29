"""Dessine les graphiques du README (docs/*.svg) à partir des derniers fichiers de results/. Aucun chiffre n'est saisi ici.

  python scripts/make_charts.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_assistant.benchmark import HEADERS, latest_results, wilson  # noqa: E402

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
W = 840


def text(x, y, s, size=13, fill=INK, anchor="start", weight=400) -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def bar(x, y, w, h, fill, rounded=True) -> str:
    """Barre carrée à la base et arrondie au bout."""
    r = min(4, w) if rounded else 0
    return (f'<path fill="{fill}" d="M{x:.1f} {y}h{w - r:.1f}a{r} {r} 0 0 1 {r} {r}v{h - 2 * r}'
            f'a{r} {r} 0 0 1 -{r} {r}h-{w - r:.1f}z"/>')


def svg(height, title, desc, parts) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" role="img" '
            'aria-labelledby="t d" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">'
            f'<title id="t">{title}</title><desc id="d">{desc}</desc>'
            f'<rect x=".5" y=".5" width="{W - 1}" height="{height - 1}" rx="8" fill="{SURFACE}" stroke="{GRID}"/>'
            + "\n".join(parts) + "</svg>\n")


def scores(results) -> str:
    """Deux mesures côte à côte, sur la même échelle, avec leur intervalle de confiance à 95 %."""
    panels = [("hit@4", "Good passage among the 4 sent to the LLM"), ("exactitude", "Correct answers (LLM judge)")]
    title = "D scores highest on both measures"
    parts, desc = [text(24, 34, title, 17, weight=600),
                   text(24, 55, "Questions out of 40. Thin line: 95% confidence interval.", 13, MUTED)], []
    top, step, width = 116, 38, 230
    for i, c in enumerate(results):
        parts.append(text(24, top + i * step + 14, f"{c}. {HEADERS[c]}"))
    for x0, (key, name) in zip((214, 536), panels):
        parts.append(text(x0, 94, name, 13, weight=600))
        bottom = top + len(results) * step - 10
        for t in (0, 10, 20, 30, 40):
            x = x0 + width * t / 40
            parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top - 8}" y2="{bottom}" stroke="{GRID}"/>')
            parts.append(text(x, bottom + 18, t, 12, MUTED, "middle"))
        for i, (c, (_, r)) in enumerate(results.items()):
            ok, n = r["mesures"][key]
            assert n == 40
            lo, hi = (x0 + width * v for v in wilson(ok, n))
            y = top + i * step
            parts.append(bar(x0, y, width * ok / n, 20, BLUE))
            parts.append(f'<path d="M{lo:.1f} {y + 10}H{hi:.1f}M{lo:.1f} {y + 6}v8M{hi:.1f} {y + 6}v8" stroke="{INK}" stroke-width="1.5" fill="none"/>')
            parts.append(text(x0 + width + 14, y + 15, ok, 14, weight=600))
            desc.append(f"{name}, {c}: {ok}/{n}")
    return svg(top + len(results) * step + 28, title, "; ".join(desc) + ".", parts)


def outcomes(results) -> str:
    """Où finit chacune des 40 questions qui ont une réponse dans les rapports."""
    kinds = [("Passage found, correct answer", BLUE, "#ffffff"), ("Passage found, no correct answer", ORANGE, INK),
             ("Good passage not found", AQUA, INK)]
    title = "Fewer missing passages, but good passages still go to waste"
    parts, desc = [text(24, 34, title, 17, weight=600),
                   text(24, 55, "What happens to the 40 questions that have an answer in the reports.", 13, MUTED)], []
    x = 24
    for name, color, _ in kinds:
        parts += [f'<rect x="{x}" y="74" width="12" height="12" rx="3" fill="{color}"/>', text(x + 18, 85, name)]
        x += 34 + 6.9 * len(name)
    top, step, x0, width, lucky = 108, 40, 214, 590, []
    for i, (c, (_, r)) in enumerate(results.items()):
        n = [0, 0, 0]
        for q in r["questions"]:
            if "recuperation" not in q:
                continue
            ok, found = bool(q.get("juge") and q["juge"]["exacte"]), q["recuperation"]["hit@4"]
            n[2 if not found else 0 if ok else 1] += 1
            if ok and not found:
                lucky.append(c)
        assert sum(n) == 40
        y, x = top + i * step, x0
        parts.append(text(24, y + 19, f"{c}. {HEADERS[c]}"))
        for k, (v, (_, color, ink)) in enumerate(zip(n, kinds)):
            w = width * v / 40
            parts += [bar(x, y, w - (2 if k < 2 else 0), 28, color, rounded=k == 2), text(x + 10, y + 19, v, 14, ink, weight=600)]
            x += w
        desc.append(f"{c}: " + ", ".join(f"{name.lower()} {v}" for v, (name, _, _) in zip(n, kinds)))
    height = top + len(results) * step + 14
    if lucky:
        note = " and ".join(f"{lucky.count(c)} in {c}" for c in dict.fromkeys(lucky))
        parts.append(text(24, height + 2, f"A few answers were judged correct without a good passage ({note}); they are counted as not found.", 12, MUTED))
        height += 22
    return svg(height, title, "; ".join(desc) + ".", parts)


if __name__ == "__main__":
    out, results = ROOT / "docs", latest_results()
    out.mkdir(exist_ok=True)
    for name, draw in (("scores", scores), ("outcomes", outcomes)):
        (out / f"{name}.svg").write_text(draw(results), encoding="utf-8")
        print(f"docs/{name}.svg")
