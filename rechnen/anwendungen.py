#!/usr/bin/env python3
"""
Anwendungen der Integralrechnung: Fläche zwischen Graphen (Folien SW11, Seite 18) und
Flächeninhalt, Bogenlänge, Volumen und Mantelfläche von Rotationskörpern (Folien SW12; die
Folien listen nur die Themen mit Papula-Seiten, die Formeln sind die aus Papula Band 1, V.10).

    from anakit.anwendungen import (area_between, rotation_volume, arc_length,
                                    surface_area)

    area_between("x^3-4x", "x^2+2x")        # SW11: Schnittpunkte −2, 0, 3; A = 253/12
    area_between("sin(x)", 0, 0, "2*pi")    # SW12: orientiert 0, absolut 4

A = ∫ₐᵇ |f − g| dx: die Schnittpunkte von f und g teilen [a, b] in Stücke, auf jedem Stück
gilt «oben minus unten». Mit g = 0 ist das die Fläche zwischen Graph und x-Achse; das orientierte
Integral ∫ₐᵇ f dx kann sich aufheben, der Flächeninhalt nicht (SW12, Flächeninhalt vs. orientierter
Flächeninhalt).

    rotation_volume("x", 0, 1)              # um die x-Achse: V = π ∫ f² dx = π/3 (Kegel)
    rotation_volume("x^2", 0, 2, "y")       # um die y-Achse: V = π ∫ x² dy = 8π
    arc_length("x", 0, 1)                   # s = ∫ √(1 + f'²) dx = √2
    surface_area("x", 0, 1)                 # M = 2π ∫ |f| √(1 + f'²) dx = π√2

Um die y-Achse gilt Papulas Form: die Kurve y = f(x) (streng monoton, a ≥ 0) begrenzt mit der
y-Achse den Körper, V = π ∫ x² dy = π ∫ₐᵇ x² |f'(x)| dx und M = 2π ∫ₐᵇ x √(1 + f'²) dx.
Alles rechnet exakt; hat √(1 + f'²) keine Stammfunktion (z. B. sin), liefert anakit einen
Näherungswert (SymPy/mpmath) und sagt das im Rechenweg.
"""

from __future__ import annotations

import sympy as sp
from sympy.calculus.util import continuous_domain

from .core import fmt, num, parse, x
from .render import Result, Step

__all__ = ["area_between", "rotation_volume", "arc_length", "surface_area",
           "AreaBetweenResult", "RotationVolumeResult", "ArcLengthResult", "SurfaceAreaResult"]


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


# ==========================================================================
# SW12: Rotationskörper, Bogenlänge
# ==========================================================================

def _intervall(a, b):
    a, b = num(a), num(b)
    if not (a.is_real and b.is_real and a.is_finite and b.is_finite):
        raise ValueError("Die Grenzen müssen endliche reelle Zahlen sein.")
    if not a < b:
        raise ValueError("Es muss a < b gelten.")
    return a, b


def _wert(integrand, a, b):
    """(exakter Wert oder None, Näherung oder None): erst symbolisch, sonst numerisch."""
    integrand = sp.simplify(integrand)
    try:
        v = sp.integrate(integrand, (x, a, b))
        if not v.has(sp.Integral):
            return sp.simplify(v), None
    except Exception:
        pass
    return None, sp.Float(sp.N(sp.Integral(integrand, (x, a, b)), 15))


def _ergebnis(res, label, wert, faktor=1):
    exact, approx = wert
    res.exact, res.approx = (None if exact is None else sp.simplify(faktor * exact)), \
        (None if approx is None else sp.N(faktor * approx, 15))
    res.value = res.exact if res.exact is not None else res.approx
    if res.exact is None:
        res.steps.append(Step("Näherung", "Für diesen Integranden gibt es keine Stammfunktion in geschlossener Form; "
                              "numerisch integriert.", [(label, res.value)], rule="numerische Integration"))
    res.summary = f"{label} = {fmt(res.value)}" + ("" if res.exact is not None else " (Näherung)")
    res.highlights = [(label, res.value)]
    if res.exact is not None:
        res.highlights.append((label + " ≈", sp.N(res.value, 6)))


class RotationVolumeResult(Result):
    """Volumen eines Rotationskörpers (Folie SW12)."""

    title = "Volumen eines Rotationskörpers"

    def __init__(self, f, a, b, axis):
        super().__init__()
        self.f, self.a, self.b, self.axis = f, a, b, axis
        self.integrand = None
        self.exact = self.approx = self.value = None

    def figure(self, dark: bool = False, **kw):
        from ..grafik.plots import plot_rotation
        return plot_rotation(self.f, self.a, self.b, self.axis, dark=dark, **kw)


def rotation_volume(f, a, b, axis="x") -> RotationVolumeResult:
    """
    Volumen bei Rotation des Graphen von f über [a, b]:
    um die x-Achse V = π ∫ f(x)² dx; um die y-Achse V = π ∫ x² dy = π ∫ x² |f'(x)| dx
    (f streng monoton, a ≥ 0; Körper zwischen Kurve und y-Achse, Papula V.10.3).

        rotation_volume("x", 0, 1).value            # π/3
        rotation_volume("sqrt(1-x^2)", -1, 1).value  # 4π/3 (Kugel)
        rotation_volume("x^2", 0, 2, "y").value      # 8π
    """
    f = parse(f)
    a, b = _intervall(a, b)
    axis = str(axis).lower()
    if axis not in ("x", "y"):
        raise ValueError("axis muss 'x' oder 'y' sein.")
    res = RotationVolumeResult(f, a, b, axis)
    S = res.steps
    if axis == "x":
        integrand = f ** 2
        S.append(Step("Formel", "Scheiben mit Radius $f(x)$ und Dicke $dx$.",
                      [("V", _L(r"\pi\int_a^b f(x)^2\,\mathrm{d}x"))], rule="Rotation um die x-Achse"))
        S.append(Step("Integrand", "", [("f(x)²", sp.simplify(integrand))]))
    else:
        if a < 0:
            raise ValueError("Für die Rotation um die y-Achse muss a ≥ 0 gelten (x ist der Radius).")
        from .integration import _monotony
        _monotony(f, a, b)   # ValueError, wenn f auf [a, b] nicht monoton ist
        d = sp.diff(f, x)
        integrand = x ** 2 * (d if sp.simplify(d.subs(x, (a + b) / 2)) >= 0 else -d)
        S.append(Step("Formel", "Kreisscheiben mit Radius $x$ und Dicke $dy$; $dy = f'(x)\\,dx$.",
                      [("V", _L(r"\pi\int_c^d x^2\,\mathrm{d}y = \pi\int_a^b x^2\,|f'(x)|\,\mathrm{d}x"))],
                      rule="Rotation um die y-Achse"))
        S.append(Step("Integrand", "", [("f'(x)", sp.simplify(d)), ("x²·|f'(x)|", sp.simplify(integrand))]))
    res.integrand = sp.simplify(integrand)
    w = _wert(integrand, a, b)
    if w[0] is not None:
        S.append(Step("Integral berechnen", "", [(_L(rf"\int_{{{sp.latex(a)}}}^{{{sp.latex(b)}}}"), w[0])],
                      rule="Hauptsatz"))
    _ergebnis(res, "V", w, sp.pi)
    return res


class ArcLengthResult(Result):
    """Bogenlänge des Graphen von f (Folie SW12)."""

    title = "Bogenlänge"

    def __init__(self, f, a, b):
        super().__init__()
        self.f, self.a, self.b = f, a, b
        self.integrand = None
        self.exact = self.approx = self.value = None

    def figure(self, dark: bool = False, **kw):
        from ..grafik.plots import plot_rotation
        return plot_rotation(self.f, self.a, self.b, "x", arc=True, dark=dark, **kw)


def _stetig_diff(f, a, b):
    """f' muss im Innern von (a, b) stetig sein (kein Pol, kein Knick); an den Rändern darf f' unendlich werden (Halbkreis)."""
    d = sp.diff(f, x)
    try:  # shortcut: |x|, sign, Piecewise werden ganz abgelehnt, auch wenn der Knick ausserhalb liegt
        ok = not d.has(sp.sign, sp.Heaviside, sp.Piecewise) and \
            continuous_domain(d, x, sp.Interval.open(a, b)) == sp.Interval.open(a, b)
    except Exception:
        ok = True  # shortcut: nicht prüfbar, dann ungeprüft rechnen
    if not ok:
        raise ValueError(f"f' ist auf ({fmt(a)}, {fmt(b)}) nicht stetig (Pol, Knick im Innern): hier rechnet anakit nicht.")


def arc_length(f, a, b) -> ArcLengthResult:
    """
    Bogenlänge s = ∫ₐᵇ √(1 + f'(x)²) dx (Folie SW12, Papula V.10.4).

        arc_length("x", 0, 1).value           # √2
        arc_length("2/3 x^(3/2)", 0, 3).value  # 14/3
    """
    f = parse(f)
    a, b = _intervall(a, b)
    _stetig_diff(f, a, b)
    d = sp.simplify(sp.diff(f, x))
    integrand = sp.simplify(sp.sqrt(1 + d ** 2))
    res = ArcLengthResult(f, a, b)
    res.integrand = integrand
    res.steps = [
        Step("Formel", "Kleine Streckenstücke $\\sqrt{dx^2 + dy^2} = \\sqrt{1 + f'(x)^2}\\,dx$ aufsummiert.",
             [("s", _L(r"\int_a^b\sqrt{1+f'(x)^2}\,\mathrm{d}x"))], rule="Bogenlänge"),
        Step("Ableitung", "", [("f'(x)", d), ("√(1 + f'²)", integrand)], rule="Ableitung"),
    ]
    w = _wert(integrand, a, b)
    if w[0] is not None:
        res.steps.append(Step("Integral berechnen", "", [("s", w[0])], rule="Hauptsatz"))
    _ergebnis(res, "s", w)
    return res


class SurfaceAreaResult(Result):
    """Mantelfläche eines Rotationskörpers (Folie SW12)."""

    title = "Mantelfläche eines Rotationskörpers"

    def __init__(self, f, a, b, axis):
        super().__init__()
        self.f, self.a, self.b, self.axis = f, a, b, axis
        self.integrand = None
        self.exact = self.approx = self.value = None

    def figure(self, dark: bool = False, **kw):
        from ..grafik.plots import plot_rotation
        return plot_rotation(self.f, self.a, self.b, self.axis, dark=dark, **kw)


def surface_area(f, a, b, axis="x") -> SurfaceAreaResult:
    """
    Mantelfläche bei Rotation des Graphen von f über [a, b] (Papula V.10.5):
    um die x-Achse M = 2π ∫ |f(x)| √(1 + f'(x)²) dx, um die y-Achse M = 2π ∫ x √(1 + f'(x)²) dx (a ≥ 0).

        surface_area("x", 0, 1).value               # π√2 (Kegelmantel)
        surface_area("sqrt(1-x^2)", -1, 1).value    # 4π (Kugel)
    """
    f = parse(f)
    a, b = _intervall(a, b)
    axis = str(axis).lower()
    if axis not in ("x", "y"):
        raise ValueError("axis muss 'x' oder 'y' sein.")
    if axis == "y" and a < 0:
        raise ValueError("Für die Rotation um die y-Achse muss a ≥ 0 gelten (x ist der Radius).")
    _stetig_diff(f, a, b)
    d = sp.simplify(sp.diff(f, x))
    wurzel = sp.simplify(sp.sqrt(1 + d ** 2))
    if axis == "x":
        mid = sp.simplify(f.subs(x, (a + b) / 2))
        radius = f if mid >= 0 else -f
        fo = r"2\pi\int_a^b |f(x)|\sqrt{1+f'(x)^2}\,\mathrm{d}x"
        rname = "Rotation um die x-Achse"
    else:
        radius = x
        fo = r"2\pi\int_a^b x\sqrt{1+f'(x)^2}\,\mathrm{d}x"
        rname = "Rotation um die y-Achse"
    integrand = sp.simplify(radius * wurzel)
    res = SurfaceAreaResult(f, a, b, axis)
    res.integrand = integrand
    res.steps = [
        Step("Formel", "Schmale Kegelstümpfe: Umfang $2\\pi\\cdot$Radius mal Bogenelement.",
             [("M", _L(fo))], rule=rname),
        Step("Integrand", "", [("f'(x)", d), ("Radius", radius), ("Radius·√(1 + f'²)", integrand)],
             rule="Bogenlänge"),
    ]
    w = _wert(integrand, a, b)
    if w[0] is not None:
        res.steps.append(Step("Integral berechnen", "", [("∫", w[0])], rule="Hauptsatz"))
    _ergebnis(res, "M", w, 2 * sp.pi)
    return res
