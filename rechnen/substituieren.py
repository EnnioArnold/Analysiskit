#!/usr/bin/env python3
"""
Semesterwoche 10: Integrationsregeln I, Substitution (Folien SW10 und Notizen).

Folien: Seite 5 (Einführung, ∫ x cos(x²) dx), 6 bis 8 (bestimmtes und unbestimmtes
Integral: Grenzen mitsubstituieren bzw. rücksubstituieren), 10 bis 12 (Beispiele 3 bis 5).

    from anakit.substituieren import substitution, substitution_inverse

    substitution("x cos(x^2)", "x^2")                  # Beispiel 1: ½ sin(x²) + C
    substitution("x sqrt(1+x^2)", "1+x^2", 0, 1)       # Beispiel 2 a: (√8 − 1)/3
    substitution("e^x/(e^x+5)", "e^x+5")               # Beispiel 4: ln(eˣ + 5) + C
    substitution_inverse("sqrt(1-x^2)", "sin(t)", 0, 1, (0, "pi/2"))   # Beispiel 5: π/4

Schema der Folien: u = g(x), u' = du/dx, dx = du/u'; das Integral in u lösen; beim
bestimmten Integral die Grenzen mitsubstituieren (u(a), u(b)), beim unbestimmten
rücksubstituieren. `substitution_inverse` ist die Form x = φ(t) (Beispiel 5).
Alles rechnet exakt; die Stammfunktion in u bestimmt SymPy.
"""

from __future__ import annotations

import sympy as sp

from .core import fmt, num, parse, x
from .render import Result, Step

__all__ = ["substitution", "substitution_inverse", "SubstitutionResult"]

_u = sp.Symbol("u", real=True)
_t = sp.Symbol("t", real=True)
_C = sp.Symbol("C")


def _L(s: str) -> str:
    return r"\!" + s


def _gleich(a, b) -> bool:
    return sp.simplify(a - b) == 0


class SubstitutionResult(Result):
    """Integral mit Substitution; `value` nur beim bestimmten Integral (Folie 6 bis 8)."""

    title = "Integration durch Substitution"

    def __init__(self, f, g, a, b):
        super().__init__()
        self.f, self.g, self.a, self.b = f, g, a, b   # g: die Substitution u = g(x)
        self.du = None          # u' = du/dx
        self.integrand_u = None  # Integrand nach der Substitution, in u
        self.G = None           # Stammfunktion in u
        self.F = None           # rücksubstituiert, in x
        self.value = None
        self.limits_u = None    # (u(a), u(b))

    def figure(self, dark: bool = False, **kw):
        from ..grafik.plots import plot_substitution
        if self.a is None:
            raise ValueError("Die Zeichnung braucht ein bestimmtes Integral (Grenzen a und b).")
        return plot_substitution(self.f, self.g, self.a, self.b, dark=dark, **kw)


def substitution(f, u, a=None, b=None) -> SubstitutionResult:
    """
    Substitution u = g(x) (Folie 5 bis 8). Ohne Grenzen: unbestimmtes Integral mit
    Rücksubstitution; mit a und b: Grenzen mitsubstituieren, u(a) und u(b) einsetzen.

        substitution("x cos(x^2)", "x^2").F                  # sin(x²)/2
        substitution("x sqrt(1+x^2)", "1+x^2", 0, 1).value   # (√8 − 1)/3

    ValueError, wenn sich f nicht als h(u)·u' schreiben lässt (die Substitution passt nicht).
    """
    f, g = parse(f), parse(u)
    if not g.has(x):
        raise ValueError("Die Substitution u = g(x) muss x enthalten.")
    definite = a is not None or b is not None
    if definite:
        if a is None or b is None:
            raise ValueError("Für ein bestimmtes Integral beide Grenzen a und b angeben.")
        a, b = num(a), num(b)
    du = sp.simplify(sp.diff(g, x))
    if du == 0:
        raise ValueError("u' = 0: das ist keine Substitution.")
    h = sp.simplify(f / du)
    hu = sp.simplify(h.subs(g, _u))
    if hu.has(x):  # shortcut: Umkehren über solve, nur wenn subs nicht reicht
        for sol in sp.solve(sp.Eq(_u, g), x):
            cand = sp.simplify(h.subs(x, sol))
            if not cand.has(x):
                hu = cand
                break
    if hu.has(x) or not _gleich(hu.subs(_u, g) * du, f):
        raise ValueError("Die Substitution passt nicht: f(x) lässt sich nicht als h(u)·u' schreiben.")
    G = sp.integrate(hu, _u)
    if G.has(sp.Integral):
        raise ValueError("Für das Integral in u findet SymPy keine Stammfunktion.")
    res = SubstitutionResult(f, g, a, b)
    res.du, res.integrand_u, res.G = du, hu, G
    S = res.steps
    S.append(Step("Substitution wählen", "Der innere Term wird $u$; $u'$ ergibt den Zusammenhang von $dx$ und $du$.",
                  [("u", g), ("u' = du/dx", du), ("dx", rf"\frac{{1}}{{{sp.latex(du)}}}\,\mathrm{{d}}u")],
                  rule="Substitution"))
    S.append(Step("Integral in u", "Alles, was $x$ enthält, kürzt sich oder wird durch $u$ ersetzt.",
                  [(_L(r"\int f(x)\,\mathrm{d}x"), _L(r"\int\left(" + sp.latex(hu) + r"\right)\mathrm{d}u"))],
                  rule="Substitution"))
    if definite:
        ua, ub = sp.simplify(g.subs(x, a)), sp.simplify(g.subs(x, b))
        res.limits_u = (ua, ub)
        S.append(Step("Grenzen mitsubstituieren", "Neue Grenzen $u(a)$ und $u(b)$.",
                      [(f"u({fmt(a)})", ua), (f"u({fmt(b)})", ub)], rule="Integrationsgrenzen substituieren"))
        S.append(Step("Stammfunktion in u", "Mit der Integrationstafel bzw. der Potenzregel.", [("G(u)", G)],
                      rule="Stammfunktion"))
        gb, ga = sp.simplify(G.subs(_u, ub)), sp.simplify(G.subs(_u, ua))
        val = sp.simplify(gb - ga)
        S.append(Step("Grenzen einsetzen", "Es gibt keine Rücksubstitution.",
                      [(_L(rf"G({fmt(ub)}) - G({fmt(ua)})"), f"{fmt(gb)} − ({fmt(ga)}) = {fmt(val)}")],
                      rule="Hauptsatz"))
        F = sp.simplify(G.subs(_u, g))
        alt = sp.simplify(F.subs(x, b) - F.subs(x, a))
        S.append(Step("Alternative: erst rücksubstituieren",
                      "Man kann auch $G(g(x))$ bilden und die alten Grenzen $a$ und $b$ einsetzen (Notizen); "
                      "dasselbe Ergebnis.",
                      [("F(x) = G(g(x))", F), (_L(rf"F({fmt(b)}) - F({fmt(a)})"), alt)],
                      rule="Rücksubstitution"))
        res.F, res.value = F, val
        if not _gleich(alt, val):  # pragma: no cover
            res.warnings.append("Beide Wege geben nicht dasselbe Ergebnis.")
        try:
            direct = sp.integrate(f, (x, a, b))
            if not direct.has(sp.Integral) and abs(complex(sp.N(direct - val))) > 1e-9:  # pragma: no cover
                res.warnings.append("Kontrolle mit SymPy weicht ab.")
        except Exception:  # pragma: no cover
            pass
        res.summary = f"I = {fmt(val)}"
        res.highlights = [("u(a)", ua), ("u(b)", ub), ("I", val)]
    else:
        S.append(Step("Stammfunktion in u", "Mit der Integrationstafel bzw. der Potenzregel.",
                      [(_L(r"\int h(u)\,\mathrm{d}u"), G + _C)], rule="Stammfunktion"))
        F = sp.simplify(G.subs(_u, g))
        S.append(Step("Rücksubstitution", "$u$ durch $g(x)$ ersetzen.", [("F(x)", F + _C)],
                      rule="Rücksubstitution"))
        probe = sp.simplify(sp.diff(F, x) - f)
        S.append(Step("Probe durch Ableiten", "Kettenregel: $F'(x) = f(x)$.",
                      [("F'(x) − f(x)", probe)], rule="Kettenregel"))
        if probe != 0 and not _gleich(sp.diff(F, x), f):  # pragma: no cover
            res.warnings.append("Die Probe F' = f geht nicht auf.")
        res.F = F
        res.summary = f"∫ f(x) dx = {fmt(F)} + C"
        res.highlights = [("F(x)", F), ("F(x) + C", F + _C)]
    return res


# ==========================================================================
# Form x = φ(t) (Folie 11, Beispiel 5)
# ==========================================================================

def _abs_weg(expr, lo, hi):
    """|e| durch ±e ersetzen, wo das Vorzeichen auf [lo, hi] feststeht (sonst ValueError)."""
    def fix(e):
        pts = [float(sp.N(lo + (hi - lo) * k / 20)) for k in range(21)]
        vals = [float(sp.N(e.subs(_t, p))) for p in pts]
        if all(v >= -1e-12 for v in vals):
            return e
        if all(v <= 1e-12 for v in vals):
            return -e
        raise ValueError("Die Wurzel wechselt auf dem t-Intervall das Vorzeichen; "
                         "das t-Intervall so wählen, dass die Substitution umkehrbar ist.")
    return expr.replace(sp.Abs, lambda e: fix(e))


def substitution_inverse(f, x_of_t, a, b, t_limits) -> SubstitutionResult:
    """
    Substitution x = φ(t) bei bestimmtem Integral (Folie 11, Beispiel 5 Viertelkreis):
    dx = φ'(t) dt, Grenzen t(a), t(b) = `t_limits`, Integrand f(φ(t))·φ'(t).

        substitution_inverse("sqrt(1-x^2)", "sin(t)", 0, 1, (0, "pi/2")).value    # π/4

    `t_limits` sind die Grenzen in t (Folie: t(x) = arcsin x, t(0) = 0, t(1) = π/2); sie
    werden geprüft: φ(t_a) = a und φ(t_b) = b.
    """
    f = parse(f)
    phi = parse(x_of_t)
    phi = phi.subs({s: _t for s in phi.free_symbols if s.name == "t"})
    a, b = num(a), num(b)
    ta, tb = num(t_limits[0]), num(t_limits[1])
    if not (_gleich(phi.subs(_t, ta), a) and _gleich(phi.subs(_t, tb), b)):
        raise ValueError("Die t-Grenzen passen nicht: es muss x(t_a) = a und x(t_b) = b gelten.")
    dphi = sp.simplify(sp.diff(phi, _t))
    raw = f.subs(x, phi) * dphi
    inner = sp.simplify(raw)
    integrand = sp.simplify(_abs_weg(inner, ta, tb))
    G = sp.integrate(integrand, _t)
    if G.has(sp.Integral):
        raise ValueError("Für das Integral in t findet SymPy keine Stammfunktion.")
    val = sp.simplify(G.subs(_t, tb) - G.subs(_t, ta))
    res = SubstitutionResult(f, phi, a, b)
    res.du, res.integrand_u, res.G, res.value, res.limits_u = dphi, integrand, G, val, (ta, tb)
    S = res.steps
    S.append(Step("Substitution wählen", "Statt $u = g(x)$ wird $x$ durch eine Funktion von $t$ ersetzt.",
                  [("x", phi), ("dx/dt", dphi)], rule="Substitution"))
    S.append(Step("Grenzen mitsubstituieren", "Umkehrfunktion $t(x)$.",
                  [(f"t({fmt(a)})", ta), (f"t({fmt(b)})", tb)], rule="Integrationsgrenzen substituieren"))
    S.append(Step("Integrand in t", "$f(\\varphi(t))\\cdot\\varphi'(t)$, mit $1-\\sin^2 t = \\cos^2 t$ vereinfacht.",
                  [(_L(r"\int f(x)\,\mathrm{d}x"), _L(r"\int\left(" + sp.latex(integrand) + r"\right)\mathrm{d}t"))],
                  rule="Substitution"))
    if sp.simplify(integrand - sp.cos(_t) ** 2) == 0:
        S.append(Step("Rechentrick für cos²",
                      "$(\\sin t\\cos t)' = \\cos^2 t - \\sin^2 t = 2\\cos^2 t - 1$, also "
                      "$2\\cos^2 t = 1 + (\\sin t\\cos t)'$; damit ist $2I = \\int 1\\,dt + [\\sin t\\cos t]$.",
                      [("2 cos²(t)", r"1 + \left(\sin(t)\cos(t)\right)'")], rule="Produktregel"))
    S.append(Step("Stammfunktion und Grenzen", "", [("G(t)", G), ("I", val)], rule="Hauptsatz"))
    res.summary = f"I = {fmt(val)}"
    res.highlights = [("I", val)]
    return res
