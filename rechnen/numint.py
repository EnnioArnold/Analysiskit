#!/usr/bin/env python3
"""
Semesterwoche 13: Numerische Integration (Folien SW13, Seiten 5 bis 13).

    from anakit.numint import quadrature, monte_carlo

    quadrature("(1-exp(-x))/x", 1, 2, 10, "trapez")    # Notizen: ≈ 0.52
    quadrature("(1-exp(-x))/x", 1, 2, 8, "simpson")    # Notizen: ≈ 0.522
    quadrature("sqrt(1+sin(x)^2)", 0, "pi/2", 10, "simpson")  # Bogenlänge cos: ≈ 1.908
    monte_carlo("sqrt(x)", 0, 1, 10000)                # ≈ 2/3

Folien SW13 (für alle Regeln h = (b − a)/n, x_k = a + k h, y_k = f(x_k)):

    Rechteckregel: A ≈ h (y₁ + y₂ + … + y_n)
    Trapezregel:   A ≈ h (y₀/2 + y₁ + … + y_{n−1} + y_n/2) = h (½ Σ₁ + Σ₂)
    Simpson-Regel: n gerade, A ≈ h/3 (y₀ + 4y₁ + 2y₂ + 4y₃ + … + 2y_{n−2} + 4y_{n−1} + y_n)
                   = h/3 (Σ₁ + 4 Σ₂ + 2 Σ₃)   (Σ₁ Enden, Σ₂ ungerade k, Σ₃ gerade innere k)
    Monte Carlo:   N Zufallspunkte im Rechteck [a, b] × [0, M]; A ≈ (Treffer unter dem Graphen)/N · (b − a) M

Die Simpson-Regel integriert statt f die Parabel durch je drei Punkte (Herleitung in den Notizen:
∫₋₁¹ p dx = (f(−1) + 4 f(0) + f(1))/3); Newton-Cotes verallgemeinert das auf Polynome höheren Grades.
In den Notizen zählt n die Doppelstreifen (h = (b − a)/(2n)); hier zählt n wie auf der Folie die
Streifen, n = 8 Streifen sind also 4 Doppelstreifen. Gerechnet wird mit float wie in SW5; der
Vergleichswert ∫ₐᵇ f dx kommt von SymPy/mpmath.
"""

from __future__ import annotations

import math
import random

import sympy as sp

from .core import parse, to_callable, x
from .render import Result, Step

__all__ = ["quadrature", "monte_carlo", "QuadratureResult", "MonteCarloResult", "RULES"]

#: Regel → Anzeigename.
RULES = {"rechteck": "Rechteckregel", "trapez": "Trapezregel", "simpson": "Simpson-Regel"}
_ALIASES = {"rectangle": "rechteck", "trapezoid": "trapez", "trapezregel": "trapez",
            "rechteckregel": "rechteck", "simpson-regel": "simpson"}
_FORMULA = {
    "rechteck": r"A \approx h\,(y_1 + y_2 + … + y_n)",
    "trapez": r"A \approx h\left(\frac{y_0}{2} + y_1 + … + y_{n-1} + \frac{y_n}{2}\right)",
    "simpson": r"A \approx \frac{h}{3}\,(y_0 + 4y_1 + 2y_2 + … + 2y_{n-2} + 4y_{n-1} + y_n)",
}


def _L(s: str) -> str:
    return s if "\\" in s else r"\!" + s


def _n(v: float, digits: int = 10) -> str:
    return f"{float(v):.{digits}g}".replace("-", "−")


def _setup(f, a, b):
    expr = parse(f)
    a_, b_ = sp.sympify(a), sp.sympify(b)
    fa, fb = float(sp.N(a_)), float(sp.N(b_))
    if not fa < fb:
        raise ValueError("Es muss a < b gelten.")
    return expr, to_callable(expr), a_, b_, fa, fb


def _exact(expr, a, b):
    """∫ₐᵇ f dx als float (mpmath-Quadratur), None wenn das nicht geht."""
    try:
        v = float(sp.Integral(expr, (x, a, b)).evalf())
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _y(fn, xk):
    try:
        y = float(fn(xk))
    except (ArithmeticError, TypeError, ValueError):
        y = math.nan
    if not math.isfinite(y):
        raise ValueError(f"f({_n(xk, 6)}) ist nicht endlich: f muss auf [a, b] definiert sein.")
    return y


class QuadratureResult(Result):
    """Rechteck-, Trapez- oder Simpson-Regel mit Wertetabelle (Folien SW13, Seiten 5, 7, 9)."""

    def __init__(self, expr, a, b, n, rule, h, rows, sums, approx, exact):
        super().__init__()
        self.f, self.a, self.b, self.n, self.rule, self.h = expr, a, b, n, rule, h
        #: Zeilen (k, x_k, y_k, Gewicht).
        self.rows = rows
        #: Teilsummen wie in den Notizen (Σ₁, Σ₂, Σ₃ je nach Regel).
        self.sums = sums
        self.approx, self.exact = approx, exact
        self.error = abs(approx - exact) if exact is not None else None
        self.title = RULES[rule]
        self.summary = f"{RULES[rule]} mit n = {n} Streifen der Breite h = {_n(h, 6)}."
        self.highlights = [(_L(r"\int_a^b f\,dx \approx"), _n(approx))]
        if self.error is not None:
            self.highlights.append(("Fehler", _n(self.error, 3)))

    @property
    def value(self) -> float:
        return self.approx

    def figure(self, dark: bool = False, **kw):
        from ..grafik.plots import plot_quadrature
        return plot_quadrature(self.f, self.a, self.b, self.n, self.rule, dark=dark, **kw)


def quadrature(f, a, b, n=4, rule: str = "trapez") -> QuadratureResult:
    """
    ∫ₐᵇ f dx näherungsweise mit n Streifen; rule 'rechteck', 'trapez' oder 'simpson'
    (Simpson: n gerade).

        quadrature("(1-exp(-x))/x", 1, 2, 10, "trapez").value   # ≈ 0.5248
        quadrature("x^2", 0, 1, 2, "simpson").value              # 1/3 (exakt für Parabeln)
    """
    rule = _ALIASES.get(str(rule).lower(), str(rule).lower())
    if rule not in RULES:
        raise ValueError("rule muss 'rechteck', 'trapez' oder 'simpson' sein.")
    n = int(n)
    if n < 1 or n > 10000:
        raise ValueError("n muss zwischen 1 und 10000 liegen.")
    if rule == "simpson" and n % 2:
        raise ValueError("Die Simpson-Regel braucht eine gerade Anzahl Streifen n (Doppelstreifen).")
    expr, fn, a_, b_, fa, fb = _setup(f, a, b)
    h = (fb - fa) / n
    rows = []
    for k in range(n + 1):
        xk = fa + k * h
        if rule == "rechteck":
            w = 0 if k == 0 else 1
        elif rule == "trapez":
            w = 0.5 if k in (0, n) else 1
        else:
            w = 1 if k in (0, n) else (4 if k % 2 else 2)
        rows.append((k, xk, _y(fn, xk) if w else None, w))
    ys = {k: y for k, _, y, _ in rows}
    if rule == "rechteck":
        sums = {"Σ": sum(ys[k] for k in range(1, n + 1))}
        approx = h * sums["Σ"]
        last = (r"A \approx h \cdot \Sigma", f"{_n(h, 6)} · {_n(sums['Σ'], 6)}")
    elif rule == "trapez":
        sums = {"Σ₁": ys[0] + ys[n], "Σ₂": sum(ys[k] for k in range(1, n))}
        approx = h * (0.5 * sums["Σ₁"] + sums["Σ₂"])
        last = (r"A \approx h\,(\frac{1}{2} \Sigma_1 + \Sigma_2)",
                f"{_n(h, 6)} · (½ · {_n(sums['Σ₁'], 6)} + {_n(sums['Σ₂'], 6)})")
    else:
        sums = {"Σ₁": ys[0] + ys[n], "Σ₂": sum(ys[k] for k in range(1, n, 2)),
                "Σ₃": sum(ys[k] for k in range(2, n, 2))}
        approx = h / 3 * (sums["Σ₁"] + 4 * sums["Σ₂"] + 2 * sums["Σ₃"])
        last = (r"A \approx \frac{h}{3}(\Sigma_1 + 4\Sigma_2 + 2\Sigma_3)",
                f"{_n(h, 6)}/3 · ({_n(sums['Σ₁'], 6)} + 4 · {_n(sums['Σ₂'], 6)} + 2 · {_n(sums['Σ₃'], 6)})")
    exact = _exact(expr, a_, b_)
    show = rows if n <= 20 else rows[:4] + rows[-3:]
    # Spalten wie in Poraths Tabelle: je Teilsumme eine Spalte, unten die Summen
    cols = list(sums)
    if rule == "rechteck":
        col = lambda k: 0
        head = "Σ (k = 1 … n)"
    elif rule == "trapez":
        col = lambda k: 0 if k in (0, n) else 1
        head = "Σ₁ (k = 0, n) │ Σ₂ (k = 1 … n−1)"
    else:
        col = lambda k: 0 if k in (0, n) else (1 if k % 2 else 2)
        head = "Σ₁ (k = 0, n) │ Σ₂ (k ungerade, ·4) │ Σ₃ (k gerade, ·2)"
    table = [("k │ x_k", head)]
    for k, xk, y, w in show:
        cells = ["·"] * len(cols)
        if y is not None:
            cells[col(k)] = _n(y, 6)
        table.append((f"{k} │ {_n(xk, 6)}", " │ ".join(cells)))
    table.append(("Summe", " │ ".join(f"{c} = {_n(v, 6)}" for c, v in sums.items())))
    steps = [
        Step("Formel", "Streifenbreite, Stützstellen und Funktionswerte wie auf der Folie.",
             [(RULES[rule], _L(_FORMULA[rule])),
              (_L(r"h = \frac{b-a}{n}"), f"({_n(fb, 6)} − {_n(fa, 6)})/{n} = {_n(h, 6)}")],
             rule=RULES[rule], note="Simpson: n gerade, je zwei Streifen bilden einen Doppelstreifen."
             if rule == "simpson" else ""),
        Step("Wertetabelle x_k = a + k h, y_k = f(x_k)",
             "" if n <= 20 else f"Gekürzt: {n + 1} Stützstellen.", table),
        Step("Teilsummen", "", [(s, _n(v, 6)) for s, v in sums.items()]),
        Step("Näherung", "", [(_L(last[0]), last[1]), (_L(r"\approx"), _n(approx))]),
    ]
    if exact is not None:
        steps.append(Step("Vergleich mit dem Integral", "",
                          [(_L(r"\int_a^b f\,dx"), _n(exact)), ("Fehler", _n(abs(approx - exact), 3))],
                          note="Fehlerordnung: Rechteck h, Trapez h², Simpson h⁴ (doppelte n, "
                               "Fehler halb / ein Viertel / ein Sechzehntel)."))
    res = QuadratureResult(expr, a_, b_, n, rule, h, rows, sums, approx, exact)
    res.steps = steps
    return res


class MonteCarloResult(Result):
    """Monte-Carlo-Integration: Trefferquote im umschliessenden Rechteck (Folie SW13, Seite 13)."""

    title = "Monte-Carlo-Integration"

    def __init__(self, expr, a, b, N, M, points, hits, approx, exact, seed):
        super().__init__()
        self.f, self.a, self.b, self.N, self.M, self.seed = expr, a, b, N, M, seed
        #: Zufallspunkte (x, y, getroffen).
        self.points = points
        self.hits, self.approx, self.exact = hits, approx, exact
        self.error = abs(approx - exact) if exact is not None else None
        self.summary = (f"{hits} von {N} Punkten liegen unter dem Graphen; der Fehler fällt "
                        "nur wie 1/√N.")
        self.highlights = [(_L(r"\int_a^b f\,dx \approx"), _n(approx, 6)), ("Treffer", f"{hits}/{N}")]
        if self.error is not None:
            self.highlights.append(("Fehler", _n(self.error, 3)))

    @property
    def value(self) -> float:
        return self.approx

    def figure(self, dark: bool = False, **kw):
        from ..grafik.plots import plot_monte_carlo
        return plot_monte_carlo(self.f, self.a, self.b, self.points, self.M, dark=dark, **kw)


def monte_carlo(f, a, b, N=1000, seed: int | None = 1) -> MonteCarloResult:
    """
    Monte-Carlo: N gleichverteilte Punkte im Rechteck [a, b] × [0, M] mit M = max f;
    A ≈ Trefferanteil · Rechteckfläche. Nur für f ≥ 0 auf [a, b] (wie auf der Folie).
    seed macht das Ergebnis wiederholbar (None: jedes Mal neu).

        monte_carlo("sqrt(x)", 0, 1, 10000).value   # ≈ 0.667
    """
    N = int(N)
    if N < 1 or N > 200000:
        raise ValueError("N muss zwischen 1 und 200000 liegen.")
    expr, fn, a_, b_, fa, fb = _setup(f, a, b)
    grid = [_y(fn, fa + (fb - fa) * i / 400) for i in range(401)]
    if min(grid) < 0:
        raise ValueError("Monte Carlo wie auf der Folie braucht f ≥ 0 auf [a, b].")
    M = max(grid) * 1.05 or 1.0
    rng = random.Random(seed)
    points, hits = [], 0
    for _ in range(N):
        px, py = rng.uniform(fa, fb), rng.uniform(0, M)
        hit = py <= _y(fn, px)
        hits += hit
        points.append((px, py, hit))
    box = (fb - fa) * M
    approx = hits / N * box
    exact = _exact(expr, a_, b_)
    steps = [
        Step("Rechteck um den Graphen", "Alle Punkte (x, y) mit a ≤ x ≤ b und 0 ≤ y ≤ M; M etwas über max f.",
             [(_L("M"), _n(M, 6)), ("Rechteckfläche", _n(box, 6))], rule="Monte-Carlo-Integration"),
        Step("Zufallspunkte zählen", "Treffer: y ≤ f(x), also unter dem Graphen.",
             [("N", N), ("Treffer", hits), ("Anteil", _n(hits / N, 6))]),
        Step("Näherung", "", [(_L(r"A \approx \frac{\text{Treffer}}{N}\cdot (b-a)\,M"), _n(approx, 6))]),
    ]
    if exact is not None:
        steps.append(Step("Vergleich mit dem Integral", "",
                          [(_L(r"\int_a^b f\,dx"), _n(exact)), ("Fehler", _n(abs(approx - exact), 3))],
                          note="Zufall: anderer seed, anderes Ergebnis; viermal mehr Punkte halbieren den Fehler etwa."))
    res = MonteCarloResult(expr, a_, b_, N, M, points, hits, approx, exact, seed)
    res.steps = steps
    return res
