#!/usr/bin/env python3
"""
Anwendungen der Integralrechnung: Fläche zwischen Graphen (Folien SW11, Seite 18) und
Flächeninhalt, Bogenlänge, Volumen und Mantelfläche von Rotationskörpern (Folien SW12).

    from anakit.anwendungen import area_between

    area_between("x^3-4x", "x^2+2x")        # SW11: Schnittpunkte −2, 0, 3; A = 253/12
    area_between("sin(x)", 0, 0, "2*pi")    # SW12: orientiert 0, absolut 4

A = ∫ₐᵇ |f − g| dx: die Schnittpunkte von f und g teilen [a, b] in Stücke, auf jedem Stück
gilt «oben minus unten». Mit g = 0 ist das die Fläche zwischen Graph und x-Achse; das orientierte
Integral ∫ₐᵇ f dx kann sich aufheben, der Flächeninhalt nicht (SW12, Flächeninhalt vs. orientierter
Flächeninhalt). Alles rechnet exakt.
"""

from __future__ import annotations

import sympy as sp

from .core import fmt, num, parse, x
from .render import Result, Step

__all__ = ["area_between", "AreaBetweenResult"]


def _L(s: str) -> str:
    return r"\!" + s


def _nullstellen(expr, lo, hi):
    """Reelle Nullstellen von expr in [lo, hi] (lo/hi dürfen None sein: ganz ℝ), sortiert."""
    dom = sp.Reals if lo is None else sp.Interval(lo, hi)
    sol = sp.solveset(expr, x, dom)
    if isinstance(sol, sp.FiniteSet):
        return sorted(sol, key=lambda v: float(sp.N(v)))
    if sol == sp.S.EmptySet:
        return []
    if lo is not None:
        from .analysis import _find_roots   # shortcut: numerisch, nicht exakt
        roots, _exact, _info = _find_roots(expr, lo, hi)
        return sorted(roots, key=lambda v: float(sp.N(v)))
    raise ValueError("Die Schnittpunkte lassen sich nicht exakt bestimmen; die Grenzen a und b angeben.")


class AreaBetweenResult(Result):
    """Fläche zwischen zwei Graphen bzw. einem Graphen und der x-Achse."""

    title = "Fläche zwischen zwei Funktionen"

    def __init__(self, f, g, a, b):
        super().__init__()
        self.f, self.g, self.a, self.b = f, g, a, b
        self.points = []     # Schnittstellen inklusive Grenzen
        self.pieces = []     # [(lo, hi, f−g positiv?, Integral von f−g)]
        self.oriented = None   # ∫ₐᵇ (f − g) dx
        self.area = None       # Σ |∫ (f − g)|

    def figure(self, dark: bool = False, **kw):
        from ..grafik.plots import plot_area_between
        return plot_area_between(self.f, self.g, self.a, self.b, dark=dark, **kw)


def area_between(f, g=0, a=None, b=None) -> AreaBetweenResult:
    """
    Fläche zwischen den Graphen von f und g, auf [a, b] oder (ohne Grenzen) zwischen den
    äussersten Schnittpunkten (Folie SW11, Seite 18). Mit g = 0: Fläche zur x-Achse.

        area_between("x^3-4x", "x^2+2x").area            # 253/12
        area_between("x^2-1", 0, -1, 1).area             # 4/3
        area_between("sin(x)", 0, 0, "2*pi").oriented    # 0 (orientiert), .area = 4
    """
    f, g = parse(f), parse(g)
    d = sp.simplify(f - g)
    if d == 0:
        raise ValueError("f und g sind gleich: die Fläche ist 0.")
    if (a is None) != (b is None):
        raise ValueError("Beide Grenzen a und b angeben, oder keine (dann zwischen den Schnittpunkten).")
    res = AreaBetweenResult(f, g, None, None)
    S = res.steps
    S.append(Step("Schnittpunkte", "Gleichsetzen: $f(x) = g(x)$." if g != 0 else "Nullstellen von $f$: $f(x) = 0$.",
                  [("f(x)", f), ("g(x)", g), ("f − g", sp.factor(d))], rule="Schnittpunkte"))
    if a is None:
        roots = _nullstellen(d, None, None)
        if len(roots) < 2:
            raise ValueError("Es gibt weniger als zwei Schnittpunkte, die Fläche ist nicht eingeschlossen; "
                             "Grenzen a und b angeben.")
        a, b = roots[0], roots[-1]
        pts = list(roots)
        S.append(Step("Eingeschlossene Fläche", "Zwischen dem kleinsten und dem grössten Schnittpunkt.",
                      [("Schnittstellen", pts)]))
    else:
        a, b = num(a), num(b)
        if not a < b:
            raise ValueError("Es muss a < b gelten.")
        inner = [r for r in _nullstellen(d, a, b) if a < r < b]
        pts = [a] + inner + [b]
        S.append(Step("Unterteilen", "Die Schnittstellen im Innern teilen $[a, b]$ in Stücke mit festem Vorzeichen.",
                      [("Stellen", pts)], rule="Aufteilen"))
    res.a, res.b, res.points = a, b, pts
    F = sp.integrate(d, x)
    if F.has(sp.Integral):
        raise ValueError("Für f − g findet SymPy keine Stammfunktion.")
    total, oriented, rows = sp.S.Zero, sp.S.Zero, []
    for lo, hi in zip(pts, pts[1:]):
        mid = (lo + hi) / 2
        sign = sp.sign(sp.simplify(d.subs(x, mid)))
        if sign == 0:  # pragma: no cover - Mittelpunkt ist keine Nullstelle
            sign = sp.sign(sp.N(d.subs(x, mid)))
        val = sp.simplify(F.subs(x, hi) - F.subs(x, lo))
        res.pieces.append((lo, hi, bool(sign > 0), val))
        total += sign * val
        oriented += val
        top, bot = ("f", "g") if sign > 0 else ("g", "f")
        rows.append((_L(rf"\int_{{{sp.latex(lo)}}}^{{{sp.latex(hi)}}}"),
                     f"{top} − {bot}: {fmt(sp.simplify(sign * val))}"))
    S.append(Step("Wertetabelle und Vorzeichen", "In der Mitte jedes Stücks prüfen, welche Funktion oben liegt.",
                  [(f"[{fmt(lo)}, {fmt(hi)}]", "f oben" if pos else "g oben") for lo, hi, pos, _ in res.pieces]))
    S.append(Step("Fläche «oben minus unten»", "Auf jedem Stück das Integral von (oben − unten), dann addieren.",
                  rows, rule="oben minus unten"))
    res.area = sp.simplify(total)
    res.oriented = sp.simplify(oriented)
    S.append(Step("Summe", "", [("A", res.area), ("orientiert ∫(f − g)", res.oriented)],
                  rule="Flächeninhalt", note="Der orientierte Flächeninhalt zählt Flächen unter g negativ; "
                  "der Flächeninhalt zählt alle positiv."))
    res.summary = f"A = {fmt(res.area)}"
    res.highlights = [("A", res.area), ("orientiert", res.oriented)]
    return res
