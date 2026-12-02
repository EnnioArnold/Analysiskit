#!/usr/bin/env python3
"""
Semesterwoche 11: Uneigentliche Integrale (Folien SW11, Seite 13 bis 16).

    from anakit.uneigentlich import improper_integral

    improper_integral("1/x^3", 1, "oo")        # Beispiel 1: konvergent, 1/2
    improper_integral("1/x", 1, "oo")          # Beispiel 2: divergent, ∞
    improper_integral("1/sqrt(1-x)", 0, 1)     # Beispiel 3: Polstelle bei 1, 2
    improper_integral("x^2 e^x", "-oo", 1)     # Notizen: e

Formeln der Folien: ∫ₐ^∞ f = lim_{b→∞} ∫ₐᵇ f, ∫_{−∞}^b f = lim_{a→−∞} ∫ₐᵇ f;
beide Grenzen unendlich: Aufteilen bei t, beide Teile müssen konvergieren;
Polstelle an einer Grenze: lim_{t→b⁻} ∫ₐᵗ f bzw. lim_{t→a⁺} ∫ₜᵇ f.
Eine Polstelle im Innern des Intervalls und Pole an beiden Grenzen sind nicht umgesetzt (TODO).
"""

from __future__ import annotations

import sympy as sp
from sympy.calculus.util import continuous_domain

from .core import fmt, num, parse, x
from .render import Result, Step

__all__ = ["improper_integral", "ImproperIntegralResult"]


def _L(s: str) -> str:
    return r"\!" + s


def _stamm(f):
    G = sp.integrate(f, x)
    if G.has(sp.Integral):
        raise ValueError("Für diese Funktion findet SymPy keine Stammfunktion.")
    # ln|·| statt ln(·): die Stammfunktion von 1/x gilt auch für x < 0
    return G.replace(sp.log, lambda e: sp.log(sp.Abs(e)))


def _pol(f, p, side) -> bool:
    """Wächst |f| bei Annäherung an p von der Seite `side` über alle Grenzen?"""
    try:
        v = sp.limit(f, x, p, side)
    except Exception:
        return False
    return v in (sp.oo, -sp.oo, sp.zoo) or (v.is_infinite is True)


def _grenzwert(expr, sym, target, direction):
    v = sp.limit(expr, sym, target, direction)
    if isinstance(v, sp.AccumBounds) or v.has(sp.nan):
        return None   # kein Grenzwert (z. B. Schwingen)
    return sp.simplify(v)


class ImproperIntegralResult(Result):
    """Uneigentliches Integral: konvergent mit Wert oder divergent (Folie 13 bis 16)."""

    title = "Uneigentliches Integral"

    def __init__(self, f, a, b):
        super().__init__()
        self.f, self.a, self.b = f, a, b
        self.kind = ""            # "unendlich" oder "Polstelle"
        self.value = None         # Wert, ±∞ bei Divergenz gegen ±∞, None ohne Grenzwert
        self.converges = False
        self.parts = []           # [(Name, Ausdruck I_s, Grenzwert)]

    def figure(self, dark: bool = False, **kw):
        from ..grafik.plots import plot_improper
        return plot_improper(self.f, self.a, self.b, dark=dark, **kw)


def improper_integral(f, a, b, t=0) -> ImproperIntegralResult:
    """
    ∫ₐᵇ f(x) dx mit unendlicher Grenze oder Polstelle an einer Grenze (Folie 13).
    `t` ist die Teilungsstelle, wenn beide Grenzen unendlich sind (Standard 0).

        improper_integral("1/x^3", 1, "oo").value     # 1/2
        improper_integral("1/x", 1, "oo").converges   # False
        improper_integral("1/sqrt(1-x)", 0, 1).value  # 2

    ValueError, wenn das Integral gar nicht uneigentlich ist (endliche Grenzen, f stetig).
    """
    f = parse(f)
    a, b, t = num(a), num(b), num(t)
    if a == b:
        raise ValueError("Die Grenzen a und b dürfen nicht gleich sein.")
    if not a < b:
        raise ValueError("Es muss a < b gelten.")
    G = _stamm(f)
    res = ImproperIntegralResult(f, a, b)
    S = res.steps
    ia, ib = a == -sp.oo, b == sp.oo
    S.append(Step("Zu berechnen", "", [(_L(rf"\int_{{{sp.latex(a)}}}^{{{sp.latex(b)}}} f(x)\,\mathrm{{d}}x"), f)],
                  rule="uneigentliches Integral"))
    parts = []   # (Name, Untergrenze, Obergrenze, Laufvariable, Ziel, Richtung)
    if ia and ib:
        res.kind = "unendlich"
        pa, pb = sp.Symbol("a", real=True), sp.Symbol("b", real=True)
        S.append(Step("Beide Grenzen unendlich", f"Aufteilen bei $t = {sp.latex(t)}$; beide Teile müssen konvergieren.",
                      [(_L(r"\int_{-\infty}^{\infty}"), _L(r"\int_{-\infty}^{t}+\int_{t}^{\infty}"))],
                      rule="Aufteilen bei t"))
        parts = [("I₁", pa, t, pa, -sp.oo, "+"), ("I₂", t, pb, pb, sp.oo, "-")]
    elif ia or ib:
        res.kind = "unendlich"
        s = sp.Symbol("b" if ib else "a", real=True)
        parts = [("I", a if ib else s, s if ib else b, s, sp.oo if ib else -sp.oo, "-" if ib else "+")]
        S.append(Step("Eine Grenze unendlich", "Obere Grenze durch $b$ ersetzen, dann $b \\to \\infty$." if ib else
                      "Untere Grenze durch $a$ ersetzen, dann $a \\to -\\infty$.", [], rule="Grenzwert"))
    else:
        pa, pb = _pol(f, a, "+"), _pol(f, b, "-")
        if not pa and not pb:
            raise ValueError("Kein uneigentliches Integral: die Grenzen sind endlich und f hat dort keine "
                             "Polstelle (definite_integral rechnet das).")
        if pa and pb:
            raise ValueError("Polstellen an beiden Grenzen: nicht umgesetzt. TODO: bei einer Stelle c teilen "
                             "und beide Teile einzeln als uneigentliche Integrale rechnen.")
        try:
            ok = continuous_domain(f, x, sp.Interval.open(a, b)) == sp.Interval.open(a, b)
        except Exception:
            ok = True  # shortcut: nicht prüfbar, dann ungeprüft rechnen
        if not ok:
            raise ValueError("f hat im Innern des Intervalls eine Polstelle: nicht umgesetzt. "
                             "TODO: an der Polstelle teilen.")
        res.kind = "Polstelle"
        s = sp.Symbol("t", real=True)
        if pb:
            parts = [("I_t", a, s, s, b, "-")]
            S.append(Step("Polstelle an der oberen Grenze", f"$x = {sp.latex(b)}$ ist Polstelle: obere Grenze durch $t$ ersetzen, "
                          f"$t \\to {sp.latex(b)}^-$.", [], rule="Grenzwert"))
        else:
            parts = [("I_t", s, b, s, a, "+")]
            S.append(Step("Polstelle an der unteren Grenze", f"$x = {sp.latex(a)}$ ist Polstelle: untere Grenze durch $t$ ersetzen, "
                          f"$t \\to {sp.latex(a)}^+$.", [], rule="Grenzwert"))
    S.append(Step("Stammfunktion", "Eine Stammfunktion $F$ von $f$.", [("F(x)", G)], rule="Stammfunktion"))
    lims = []
    for name, lo, hi, sym, target, d in parts:
        ex = sp.simplify(G.subs(x, hi) - G.subs(x, lo))
        S.append(Step(f"Integral bis zur Ersatzgrenze ({name})", "Mit der Stammfunktion über das endliche Stück.",
                      [(_L(name), ex)], rule="Hauptsatz"))
        lim = _grenzwert(ex, sym, target, d)
        lims.append(lim)
        word = "kein Grenzwert" if lim is None else fmt(lim)
        S.append(Step(f"Grenzwert ({name})", f"{sym.name} läuft gegen {fmt(target)}.",
                      [(_L(rf"\lim {name}"), word)], rule="Grenzwert"))
        res.parts.append((name, ex, lim))
    if any(l is None for l in lims):
        res.value, res.converges = None, False
    elif any(l.is_infinite for l in lims):
        inf = [l for l in lims if l.is_infinite]   # ∞ und −∞ gegeneinander: kein Wert
        res.value, res.converges = (inf[0] if all(l == inf[0] for l in inf) else None), False
    else:
        res.value, res.converges = sp.simplify(sum(lims)), True
    if res.converges:
        res.summary = f"konvergent: I = {fmt(res.value)}"
        S.append(Step("Ergebnis", "Der Grenzwert existiert und ist endlich: das Integral konvergiert.",
                      [("I", res.value)], rule="konvergent"))
        res.highlights = [("I", res.value)]
    else:
        res.summary = "divergent" + (f": I = {fmt(res.value)}" if res.value is not None else "")
        S.append(Step("Ergebnis", "Es gibt keinen endlichen Grenzwert: das Integral divergiert.",
                      [("I", res.value if res.value is not None else "kein Grenzwert")], rule="divergent"))
        res.highlights = [("I", res.value if res.value is not None else "divergent")]
    return res
