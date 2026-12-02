#!/usr/bin/env python3
"""
Semesterwoche 11: Integrationsregeln II, partielle Integration (Folien SW11).

Folien: Seite 5 (Formel aus der Produktregel), 6 bis 11 (Beispiele 1 bis 6).

    from anakit.partiell import by_parts, by_parts_cycle, parts_recursion

    by_parts("x e^x")                # Beispiel 1: (x − 1)eˣ + C
    by_parts("x^2 cos(x)")           # Beispiel 2: mehrfach, (x² − 2) sin x + 2x cos x + C
    by_parts_cycle("cos(x)^2")       # Beispiel 3: Sackgasse mit Ausweg, ½(x + sin x cos x)
    by_parts("ln(x)")                # Beispiel 4: Rechentrick ·1, x(ln x − 1) + C
    by_parts("ln(x)", a=1, b=5)      # Beispiel 5: 5 ln 5 − 4
    parts_recursion(3)               # Beispiel 6: Iₙ = xⁿeˣ − n·Iₙ₋₁

Formel: ∫ u·v' dx = u·v − ∫ u'·v dx; bestimmt: [u·v]ₐᵇ − ∫ₐᵇ u'·v dx. Man leitet den einen Faktor
ab (u) und integriert den anderen (v'); `by_parts` wählt u selbst (Logarithmus und Arcus-Funktionen
zuerst, dann Polynome), `u=` überschreibt das. Alles rechnet exakt.
"""

from __future__ import annotations

import sympy as sp

from .core import fmt, num, parse, x
from .render import Result, Step

__all__ = ["by_parts", "by_parts_cycle", "parts_recursion",
           "PartsResult", "PartsCycleResult", "PartsRecursionResult"]

_C = sp.Symbol("C")


def _L(s: str) -> str:
    return r"\!" + s


def _gleich(a, b) -> bool:
    return sp.simplify(a - b) == 0


def _braucht_teile(g) -> bool:
    """Produkt aus nichtkonstantem Polynom und einem Nicht-Polynom: hier hilft partielle Integration."""
    fs = sp.Mul.make_args(sp.expand(g))
    has_poly = any(t.is_polynomial(x) and t.has(x) for t in fs)
    return has_poly and any(not t.is_polynomial(x) for t in fs)


def _waehle(g):
    """Aufteilung g = u·v': Logarithmus/Arcus zuerst, dann das Polynom; sonst (g, 1) bei einem Faktor."""
    fs = sp.Mul.make_args(g)
    for t in fs:
        if t.has(sp.log, sp.atan, sp.asin, sp.acos):
            return t, sp.simplify(g / t)
    for t in fs:
        if t.is_polynomial(x) and t.has(x):
            return t, sp.simplify(g / t)
    raise ValueError("Keine passende Aufteilung u·v' gefunden; u selbst angeben (u=...).")


class PartsResult(Result):
    """Partielle Integration, ggf. mehrfach (Folie 5 bis 9)."""

    title = "Partielle Integration"

    def __init__(self, f, a, b):
        super().__init__()
        self.f, self.a, self.b = f, a, b
        self.F = None           # Stammfunktion (ohne C)
        self.value = None       # bestimmtes Integral
        self.rounds = []        # [(u, v', u', v), …]

    def figure(self, dark: bool = False, **kw):
        from ..grafik.plots import plot_area_function
        if self.a is None:
            raise ValueError("Die Zeichnung braucht ein bestimmtes Integral (Grenzen a und b).")
        return plot_area_function(self.f, self.a, self.b, dark=dark, **kw)


def by_parts(f, u=None, a=None, b=None, max_rounds: int = 5) -> PartsResult:
    """
    ∫ u·v' dx = u·v − ∫ u'·v dx (Folie 5), so oft wie nötig (Folie 8). Ohne Grenzen:
    unbestimmtes Integral mit Probe; mit a und b: bestimmtes Integral (Folie 10).

        by_parts("x e^x").F                    # (x − 1)·eˣ
        by_parts("x^2 cos(x)").F               # x² sin x + 2x cos x − 2 sin x
        by_parts("ln(x)", a=1, b=5).value      # 5 ln 5 − 4

    `u` ist der Faktor, der abgeleitet wird; ohne Angabe wählt anakit: ln und Arcus-Funktionen,
    sonst das Polynom. Bei einem einzelnen Faktor gilt v' = 1 (Rechentrick, Folie 9).
    """
    f = parse(f)
    definite = a is not None or b is not None
    if definite:
        if a is None or b is None:
            raise ValueError("Für ein bestimmtes Integral beide Grenzen a und b angeben.")
        a, b = num(a), num(b)
    res = PartsResult(f, a, b)
    S = res.steps
    S.append(Step("Formel", "Aus der Produktregel folgt: $\\int u\\,v'\\,dx = u\\,v - \\int u'\\,v\\,dx$.",
                  [("∫ u·v'", _L(r"u\,v-\int u'\,v\,\mathrm{d}x"))], rule="partielle Integration"))
    cur, acc, sign = f, sp.S.Zero, 1
    first = parse(u) if u is not None else None
    for rnd in range(1, max_rounds + 1):
        if first is not None and rnd == 1:
            uu, vp = first, sp.simplify(cur / first)
            if vp.has(sp.zoo) or uu == 0:
                raise ValueError("u darf nicht 0 sein.")
        else:
            uu, vp = _waehle(cur)
        v = sp.integrate(vp, x)
        if v.has(sp.Integral):
            raise ValueError("v' lässt sich nicht integrieren; eine andere Aufteilung u·v' wählen.")
        up = sp.simplify(sp.diff(uu, x))
        res.rounds.append((uu, vp, up, v))
        nxt = sp.simplify(up * v)
        sub = f" (Durchgang {rnd})" if rnd > 1 else ""
        S.append(Step("Aufteilen in u und v'" + sub,
                      "Der Faktor $u$ wird abgeleitet, $v'$ integriert (ohne Konstante).",
                      [("u", uu), ("v'", vp), ("u'", up), ("v", v)], rule="partielle Integration"))
        acc += sign * uu * v
        sign = -sign
        cur = nxt
        S.append(Step("Einsetzen in die Formel", "",
                      [(_L(r"\int u'\,v\,\mathrm{d}x"), _L(r"\int\left(" + sp.latex(cur) + r"\right)\mathrm{d}x"))]))
        if not _braucht_teile(cur):
            break
    else:
        raise ValueError(f"Auch nach {max_rounds} Durchgängen ist das Integral nicht gelöst.")
    rest = sp.integrate(cur, x)
    if rest.has(sp.Integral):
        raise ValueError("Das Restintegral findet SymPy nicht.")
    F = sp.simplify(acc + sign * rest)
    S.append(Step("Restintegral lösen", "Dieses Integral ist ohne weiteres Produkt lösbar.",
                  [(_L(r"\int u'\,v\,\mathrm{d}x"), rest)], rule="Stammfunktion"))
    res.F = F
    if definite:
        Fa, Fb = sp.expand(F.subs(x, a)), sp.expand(F.subs(x, b))
        val = sp.expand(Fb - Fa)  # expand statt simplify: 5 ln 5 − 4 bleibt, wird nicht zu ln 3125 − 4
        res.value = val
        S.append(Step("Grenzen einsetzen", "Bestimmtes Integral: $[u\\,v]_a^b - \\int_a^b u'\\,v\\,dx$.",
                      [("F(x)", F), (_L(rf"F({fmt(b)}) - F({fmt(a)})"), f"{fmt(Fb)} − ({fmt(Fa)}) = {fmt(val)}")],
                      rule="Hauptsatz"))
        try:
            direct = sp.integrate(f, (x, a, b))
            if not direct.has(sp.Integral) and abs(complex(sp.N(direct - val))) > 1e-9:  # pragma: no cover
                res.warnings.append("Kontrolle mit SymPy weicht ab.")
        except Exception:  # pragma: no cover
            pass
        res.summary = f"I = {fmt(val)}"
        res.highlights = [("I", val)]
    else:
        probe = sp.simplify(sp.diff(F, x) - f)
        S.append(Step("Probe durch Ableiten", "$F'(x) = f(x)$ (Folie 6).",
                      [("F'(x) − f(x)", probe)], rule="Produktregel"))
        if probe != 0:  # pragma: no cover
            res.warnings.append("Die Probe F' = f geht nicht auf.")
        res.summary = f"∫ f(x) dx = {fmt(F)} + C"
        res.highlights = [("F(x)", F), ("F(x) + C", F + _C)]
    return res


# ==========================================================================
# Sackgasse mit Ausweg (Folie 8, Beispiel 3)
# ==========================================================================

class PartsCycleResult(Result):
    """∫ cos² bzw. sin²: die Integrale kehren zurück, man löst nach I auf (Folie 8)."""

    title = "Partielle Integration mit Ausweg"

    def __init__(self, f):
        super().__init__()
        self.f = f
        self.F = None

    def figure(self, dark: bool = False, **kw):
        from ..grafik.plots import plot_area_function
        return plot_area_function(self.f, 0, 2, dark=dark, **kw)


def by_parts_cycle(f) -> PartsCycleResult:
    """
    ∫ cos²(x) dx und ∫ sin²(x) dx (Folie 8, Beispiel 3): einmal partiell integrieren, das
    Restintegral mit sin² + cos² = 1 auf I zurückführen und nach I auflösen.

        by_parts_cycle("cos(x)^2").F      # (x + sin x cos x)/2
        by_parts_cycle("sin(x)^2").F      # (x − sin x cos x)/2

    TODO: andere zyklische Fälle (eˣ sin x) sind nicht umgesetzt.
    """
    f = parse(f)
    s, c = sp.sin(x), sp.cos(x)
    if _gleich(f, c ** 2):
        name, u1, v1, sg, other = "cos", c, s, 1, s ** 2
    elif _gleich(f, s ** 2):
        name, u1, v1, sg, other = "sin", s, -c, -1, c ** 2
    else:
        raise ValueError("by_parts_cycle rechnet nur cos(x)^2 und sin(x)^2 (Folie 8). "
                         "TODO: weitere zyklische Fälle.")
    res = PartsCycleResult(f)
    a1 = sg * s * c   # u·v
    S = res.steps
    S.append(Step("Erste partielle Integration", "Beide Faktoren sind gleich; $u = %s$, $v' = %s$." % (name, name),
                  [("u₁", u1), ("v₁", v1), (_L(r"\int f\,\mathrm{d}x"), _L(sp.latex(a1) + r"+\int " + sp.latex(other) + r"\,\mathrm{d}x"))],
                  rule="partielle Integration"))
    S.append(Step("Sackgasse", "Eine zweite partielle Integration führt zum Ausgangsintegral zurück "
                  "(ohne Fortschritt).", [], rule="partielle Integration",
                  note="Folie 8: die zweite Anwendung gibt wieder ∫ cos²(x) dx bzw. ∫ sin²(x) dx."))
    S.append(Step("Ausweg: Pythagoras", "$\\sin^2 x = 1 - \\cos^2 x$ (bzw. umgekehrt) macht aus dem Restintegral $x - I$.",
                  [(_L(r"\int " + sp.latex(other) + r"\,\mathrm{d}x"), _L(r"\int 1\,\mathrm{d}x-I = x + C_1 - I"))],
                  rule="Pythagoras"))
    S.append(Step("Nach I auflösen", "$I = %s + x - I + C_1$, also $2I = %s + x + C_1$." % (sp.latex(a1), sp.latex(a1)),
                  [("2I", a1 + x)], rule="Auflösen nach I"))
    F = sp.expand((a1 + x) / 2)
    res.F = F
    probe = sp.simplify(sp.diff(F, x) - f)
    S.append(Step("Ergebnis mit Probe", "$C = C_1/2$.", [("I", F + _C), ("F' − f", probe)]))
    res.summary = f"∫ f(x) dx = {fmt(F)} + C"
    res.highlights = [("F(x)", F), ("F(x) + C", F + _C)]
    return res


# ==========================================================================
# Rekursionsformel (Folie 9, Beispiel 6)
# ==========================================================================

class PartsRecursionResult(Result):
    """Iₙ = ∫ xⁿ eˣ dx mit Iₙ = xⁿ eˣ − n·Iₙ₋₁ (Folie 9)."""

    title = "Rekursionsformel für ∫ xⁿ eˣ dx"

    def __init__(self, n):
        super().__init__()
        self.n = n
        self.values: list = []   # [I₀, I₁, …, Iₙ] ohne Konstante

    def figure(self, dark: bool = False, **kw):
        from ..grafik.plots import plot_function
        return plot_function(self.values[-1], dark=dark, **kw)


def parts_recursion(n) -> PartsRecursionResult:
    """
    Rekursion Iₙ = xⁿ eˣ − n·Iₙ₋₁ mit I₀ = eˣ (Folie 9), bis I_n ausgerechnet.

        parts_recursion(3).values[3]    # (x³ − 3x² + 6x − 6)·eˣ

    Die Integrationskonstanten (C₀, C₁, …) lässt anakit weg; sie fassen sich zu einem C zusammen.
    """
    n = num(n)
    if not (n.is_Integer and 0 <= n <= 12):
        raise ValueError("n muss eine ganze Zahl von 0 bis 12 sein.")
    n = int(n)
    res = PartsRecursionResult(n)
    S = res.steps
    S.append(Step("Rekursionsformel herleiten", "Partiell integrieren mit $u = x^n$ und $v' = e^x$.",
                  [("u, v'", "u = x^n,\\; v' = e^x"), ("u', v", "u' = n x^{n-1},\\; v = e^x"),
                   (_L("I_n"), _L(r"x^n e^x - n\int x^{n-1}e^x\,\mathrm{d}x = x^n e^x - n\,I_{n-1}"))],
                  rule="partielle Integration"))
    vals = [sp.exp(x)]
    S.append(Step("Start", "$I_0 = \\int e^x\\,dx$.", [(_L("I_0"), vals[0] + _C)], rule="Stammfunktion"))
    for k in range(1, n + 1):
        vals.append(sp.expand(x ** k * sp.exp(x) - k * vals[-1]))
        S.append(Step(f"I_{k}", f"$I_{{{k}}} = " + ("x" if k == 1 else f"x^{{{k}}}") + f"\\,e^x - {k}\\,I_{{{k - 1}}}$.",
                      [(_L(f"I_{{{k}}}"), sp.factor(vals[k]) if k > 1 else vals[k])],
                      rule="Rekursion"))
    res.values = [sp.simplify(v) for v in vals]
    for k, v in enumerate(res.values):
        if not _gleich(sp.diff(v, x), x ** k * sp.exp(x)):  # pragma: no cover
            res.warnings.append(f"Probe für I_{k} geht nicht auf.")
    top = sp.collect(sp.expand(res.values[-1] / sp.exp(x)), x)
    S.append(Step("Probe", "Jedes $I_k$ abgeleitet gibt $x^k e^x$.",
                  [(_L(f"I_{{{n}}}"), sp.expand(top) * sp.exp(x))]))
    res.summary = f"I_{n} = {fmt(sp.factor(res.values[-1]))} + C"
    res.highlights = [(_L(f"I_{{{n}}}"), sp.factor(res.values[-1]))]
    return res
