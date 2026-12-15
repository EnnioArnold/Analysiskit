"""
Vom Ergebnis einer Seite zum Animationsauftrag, für die Szenen aus GROUP_SCENES und die
Aufgaben, die eine vorhandene Szene mitbenutzen (Kurvenüberblick, Sonderfall, Hauptsatz).

job_for_result(page, p, result, quality, theme) gibt zurück:
    AnimationJob  — fertig zum Rendern
    str           — Satz, warum es hier keine Animation gibt
    None          — diese Aufgabe regelt app/anakit_qt.anim_job_for wie bisher

Die Zahlen kommen aus dem exakten Ergebnis der Seite, damit Animation und Rechenweg
nicht auseinanderlaufen. Ohne Qt, darum auch ohne Fenster testbar.
"""

from __future__ import annotations

import math

import sympy as sp

X = sp.Symbol("x")


def _txt(expr, var=None) -> str:
    """Term als Text in x (die Szenen werten Funktionen von x aus)."""
    e = sp.sympify(expr)
    if var is not None and var != X:
        e = e.subs(var, X)
    # Symbole, die »x« heissen, aber andere Annahmen tragen, auf ein x vereinheitlichen
    e = e.subs({s: X for s in e.free_symbols if s.name == "x"})
    return sp.sstr(e)


def _lab(expr) -> str:
    from .plots import _pretty
    return _pretty(sp.sympify(expr))


def _f(v) -> float:
    return float(sp.N(sp.sympify(v)))


def _pad(lo: float, hi: float, k: float = 0.15) -> tuple[float, float]:
    d = (hi - lo) or 1.0
    return lo - k * d, hi + k * d


def _num_in(p: dict, key: str):
    from ..core import parse
    text = (p.get(key) or "").strip()
    if not text:
        return None
    return _f(parse(text))


def _fx(result):
    return getattr(result, "f", None)


def _build(scene, f, quality, theme, **kw):
    from .anim import build_job
    return build_job(scene, f, quality=quality, theme=theme, **kw)


def job_for_result(page: str, p: dict, result, quality: str, theme):
    action = p.get("method" if page == "steigung" else "action") or _DEFAULT.get(page)
    try:
        handler = _HANDLERS.get((page, action))
        if handler is None:
            return None
        return handler(p, result, quality, theme)
    except Exception as exc:                                   # pragma: no cover - Meldung statt Absturz
        return f"Die Animation lässt sich nicht vorbereiten: {exc}"


# --------------------------------------------------------------------------
# Differenzieren
# --------------------------------------------------------------------------

def _line(p, result, q, theme):
    x1, y1, x2, y2 = (_num_in(p, k) for k in ("p1x", "p1y", "p2x", "p2y"))
    if None in (x1, y1, x2, y2):
        return "Die Animation braucht beide Punkte."
    if x1 == x2:
        f = "0"
    else:
        m = (y2 - y1) / (x2 - x1)
        f = f"{m}*x + {y1 - m * x1}"
    lo, hi = sorted((x1, x2))
    pad = max(1.0, 0.4 * (hi - lo))
    return _build("line_two_points", f, q, theme, xlim=(lo - pad, hi + pad),
                  extra={"p1": [x1, y1], "p2": [x2, y2]})


def _numdiff(p, r, q, theme):
    x0 = _f(r.x0)
    exact = None if r.exact is None else _f(r.exact)
    return _build("numdiff", _txt(r.f), q, theme, x0=x0, xlim=(x0 - 2.0, x0 + 2.0),
                  extra={"kind": r.kind, "h": float(r.h), "exact": exact})


def _errtab(p, r, q, theme):
    rows = [[float(h), float(v), float(e)] for h, v, e in r.rows]
    return _build("diff_error", _txt(r.f), q, theme, x0=_f(r.x0), xlim=(0.0, 1.0),
                  extra={"kind": r.kind, "rows": rows, "best_h": float(r.best_h)})


def _optimum(p, r, q, theme):
    if r.best is None or r.objective is None:
        return "Ohne Optimum gibt es nichts zu animieren."
    var = r.var
    params = sorted((s for s in sp.sympify(r.objective).free_symbols if s != var), key=lambda s: s.name)
    subs = {s: 1 for s in params}
    Z = sp.sympify(r.objective).subs(subs)
    best = _f(sp.sympify(r.best).subs(subs))
    value = _f(sp.sympify(r.best_value).subs(subs))
    span = max(1.5, abs(best))
    lo, hi = best - span, best + span
    if r.domain is not None:
        dlo, dhi = (sp.sympify(v).subs(subs) for v in r.domain)
        if dlo.is_finite:
            lo = _f(dlo)
        if dhi.is_finite:
            hi = _f(dhi)
    if not lo < hi:
        return "Der Bereich der Zielfunktion ist leer."
    return _build("optimum", _txt(Z, var), q, theme, xlim=(lo, hi),
                  extra={"var": var.name, "goal": r.goal, "best": best, "value": value,
                         "label": _lab(r.objective),
                         "params": ", ".join(f"{s.name} = 1" for s in params)})


def _hoeher_basics(p, r, q, theme):
    return _build("curve_analysis", _txt(r.f), q, theme)


def _hoeher_higher(p, r, q, theme):
    x0 = _f(r.x0)
    n = max(1, min(int(r.k), 10))
    return _build("taylor", _txt(r.f), q, theme, x0=x0, n=n,
                  title=f"Sonderfall: Taylor-Polynome bis Grad {n} um x₀ = {sp.sstr(r.x0)}")


# --------------------------------------------------------------------------
# Integralrechnung
# --------------------------------------------------------------------------

def _area(f, a, b, q, theme, title=""):
    from .plots import _Fn, _auto_xlim
    lo, hi = _auto_xlim(_Fn(_txt(f)))
    if b is None:                    # Flächenfunktion ohne obere Grenze: bis zum Rand des Ausschnitts
        lo, hi = min(lo, a - 1.0), max(hi, a + 2.0)
        b = hi
    else:
        lo, hi = _pad(min(a, b), max(a, b))
    return _build("area_function", _txt(f), q, theme, a=a, b=b, xlim=(lo, hi), title=title,
                  extra={"label": _lab(f), "F": ""})


def _area_function(p, r, q, theme):
    return _area(r.f, _f(r.a), None, q, theme)


def _ftc(p, r, q, theme):
    a, b = _f(r.a), _f(r.b)
    return _area(r.f, a, b, q, theme, title="Hauptsatz: ∫ₐᵇ f dx = F(b) − F(a)")


def _integral_ftc(p, r, q, theme):
    a, b = _num_in(p, "a"), _num_in(p, "b")
    from ..core import parse
    return _area(parse(p.get("f", "")), a, b, q, theme, title="Hauptsatz: ∫ₐᵇ f dx = F(b) − F(a)")


def _integral_limit(p, r, q, theme):
    from ..core import parse
    return _build("riemann", _txt(parse(p.get("f", ""))), q, theme, a=_num_in(p, "a"),
                  b=_num_in(p, "b"), n=2,
                  title="Grenzwert der Obersumme: n → ∞")


def _anti(p, r, q, theme):
    from .plots import _Fn, _auto_xlim
    F = getattr(r, "F", None)
    if F is None:
        return "Ohne Stammfunktion gibt es nichts zu animieren."
    f = _txt(r.f)
    return _build("antiderivative", f, q, theme, xlim=_auto_xlim(_Fn(f)),
                  extra={"F": _txt(F), "label": _lab(F), "f_label": _lab(r.f)})


def _props(p, r, q, theme):
    a, b = _f(r.a), _f(r.b)
    c = (a + b) / 2 if r.c is None else _f(r.c)
    lo, hi = _pad(min(a, b, c), max(a, b, c))
    return _build("integral_props", _txt(r.f), q, theme, a=a, b=b, xlim=(lo, hi),
                  extra={"c": c, "label": _lab(r.f)})


def _subst(p, r, q, theme):
    if r.a is None or r.b is None or r.limits_u is None:
        return ("Die Animation vergleicht zwei Flächen und braucht darum Grenzen a und b "
                "(bestimmtes Integral).")
    a, b = _f(r.a), _f(r.b)
    ua, ub = (_f(v) for v in r.limits_u)
    mode = "x" if p.get("action") == "x" else "u"
    var = sp.Symbol("t" if mode == "x" else "u")
    h = sp.sympify(r.integrand_u)
    hvar = next((s for s in h.free_symbols if s.name == var.name), var)
    g = sp.sympify(r.g)
    gvar = next((s for s in g.free_symbols if s.name in ("x", "t")), X)
    return _build("substitution", _txt(r.f), q, theme, a=a, b=b, xlim=_pad(min(a, b), max(a, b)),
                  extra={"g": _txt(g, gvar), "h": _txt(h, hvar), "ua": ua, "ub": ub,
                         "var": var.name, "mode": mode, "slim": list(_pad(min(ua, ub), max(ua, ub))),
                         "label_f": _lab(r.f), "label_h": f"h({var.name}) = {_lab(h)}",
                         "label_g": (f"x = {_lab(g)}" if mode == "x" else f"u = {_lab(g)}"),
                         "value": _f(r.value)})


def _parts(p, r, q, theme):
    if r.a is None or r.b is None:
        return ("Die Animation zeigt die drei Teile als Flächen und braucht darum Grenzen a und b "
                "(bestimmtes Integral).")
    if not r.rounds:
        return "Ohne Schritt der partiellen Integration gibt es nichts zu animieren."
    u, dv, du, v = r.rounds[0]
    a, b = _f(r.a), _f(r.b)
    return _build("parts", _txt(r.f), q, theme, a=a, b=b, xlim=_pad(a, b),
                  extra={"u": _txt(u), "v": _txt(v), "du": _txt(du), "u_label": _lab(u),
                         "dv_label": _lab(dv), "du_label": _lab(du), "v_label": _lab(v),
                         "value": _f(r.value)})


def _recursion(p, r, q, theme):
    sub = "₀₁₂₃₄₅₆₇₈₉"
    idx = lambda k: "".join(sub[int(d)] for d in str(k))     # noqa: E731
    rows = [[f"I{idx(k)}", _lab(v)] for k, v in enumerate(r.values)]
    return _build("recursion", "exp(x)", q, theme, xlim=(0.0, 1.0),
                  extra={"rows": rows, "rule": "Iₙ = ∫ xⁿ eˣ dx = xⁿ eˣ − n · Iₙ₋₁"})


# --------------------------------------------------------------------------
# Anwendungen
# --------------------------------------------------------------------------

def _between(p, r, q, theme):
    pieces = [[_f(lo), _f(hi), bool(pos), _f(val)] for lo, hi, pos, val in r.pieces]
    if not pieces:
        return "Zwischen f und g liegt keine Fläche."
    lo, hi = pieces[0][0], pieces[-1][1]
    return _build("area_between", _txt(r.f), q, theme, xlim=_pad(lo, hi),
                  extra={"g": _txt(r.g), "pieces": pieces, "area": _f(r.area),
                         "label_f": _lab(r.f), "label_g": _lab(r.g)})


def _improper(p, r, q, theme):
    from .plots import _Fn
    a, b = sp.sympify(r.a), sp.sympify(r.b)
    t = _num_in(p, "t") or 0.0
    fn = _Fn(_txt(r.f))
    steps = []
    for name, expr, lim in r.parts:
        syms = list(sp.sympify(expr).free_symbols)
        s = syms[0] if syms else sp.Symbol("b")
        if s.name == "b":
            fixed = t if a == -sp.oo else _f(a)
            target = math.inf
        elif s.name == "a":
            fixed = t if b == sp.oo else _f(b)
            target = -math.inf
        else:                                    # Polstelle an a oder b
            fa, fb = _f(a), _f(b)
            eps = 1e-6 * (fb - fa)
            pole_at_b = abs(fn(fb - eps)) > abs(fn(fa + eps))
            fixed, target = (fa, fb) if pole_at_b else (fb, fa)
        if math.isinf(target):
            Rs = [fixed + math.copysign(d, target) for d in (1, 2, 5, 10, 50, 1000)]
        else:
            d = target - fixed
            Rs = [target - d * k for k in (0.5, 0.25, 0.1, 0.01, 0.001)]
        Is = []
        fexpr = sp.lambdify(s, expr, "mpmath")
        for R in Rs:
            try:
                Is.append(float(sp.re(complex(fexpr(R)))))
            except Exception:
                Is.append(float("nan"))
        steps.append({"name": f"{name.replace('_t', 'ₜ')} mit beweglicher Grenze {s.name}", "var": s.name, "fixed": fixed,
                      "R": Rs, "I": Is, "lim": "existiert nicht" if lim is None else _lab(lim)})
    fin = [v for v in (a, b) if v.is_finite]
    if len(fin) == 2:
        lo, hi = _pad(_f(fin[0]), _f(fin[1]))
    elif len(fin) == 1:
        v = _f(fin[0])
        lo, hi = (v - 1.0, v + 10.0) if b == sp.oo else (v - 10.0, v + 1.0)
    else:
        lo, hi = t - 6.0, t + 6.0
    show = lambda v: "∞" if v == sp.oo else ("−∞" if v == -sp.oo else _lab(v))   # noqa: E731
    value = None if not r.converges or r.value is None else _lab(r.value)
    return _build("improper", _txt(r.f), q, theme, xlim=(lo, hi),
                  extra={"steps": steps, "value": value,
                         "label_f": _lab(r.f), "label": f"∫ von {show(a)} bis {show(b)} f(x) dx"})


_FORMULA = {("volume", "x"): "V = π ∫ₐᵇ f(x)² dx", ("volume", "y"): "V = π ∫ x² dy",
            ("surface", "x"): "M = 2π ∫ₐᵇ f·√(1 + f′²) dx", ("surface", "y"): "M = 2π ∫ₐᵇ x·√(1 + f′²) dx"}


def _rotation(scene):
    def handler(p, r, q, theme):
        a, b = _f(r.a), _f(r.b)
        axis = r.axis if r.axis in ("x", "y") else "x"
        return _build(scene, _txt(r.f), q, theme, a=a, b=b, xlim=(a, b),
                      extra={"value": _f(r.value), "exact": _lab(r.value), "axis": axis,
                             "integrand": _txt(r.integrand), "label": _lab(r.f),
                             "formula": _FORMULA[(scene, axis)]})
    return handler


def _arc(p, r, q, theme):
    a, b = _f(r.a), _f(r.b)
    return _build("arc_length", _txt(r.f), q, theme, a=a, b=b, xlim=_pad(a, b),
                  extra={"value": _f(r.value), "exact": _lab(r.value), "label": _lab(r.f)})


#: Aktion, wenn p keine nennt (wie in den calc_*-Funktionen der App).
_DEFAULT = {"steigung": "sek12", "numerik": "newton", "optimierung": "opt", "hoeher": "mac",
            "integral": "sums", "hauptsatz": "ftc", "substitution": "u", "partiell": "parts",
            "anwendungen": "between"}

_HANDLERS = {
    ("steigung", "line"): _line,
    ("numerik", "numdiff"): _numdiff,
    ("numerik", "errtab"): _errtab,
    ("optimierung", "opt"): _optimum,
    ("hoeher", "basics"): _hoeher_basics,
    ("hoeher", "higher"): _hoeher_higher,
    ("integral", "limit"): _integral_limit,
    ("integral", "ftc"): _integral_ftc,
    ("hauptsatz", "area"): _area_function,
    ("hauptsatz", "ftc"): _ftc,
    ("hauptsatz", "anti"): _anti,
    ("hauptsatz", "props"): _props,
    ("substitution", "u"): _subst,
    ("substitution", "x"): _subst,
    ("partiell", "parts"): _parts,
    ("partiell", "cycle"): _anti,
    ("partiell", "rec"): _recursion,
    ("anwendungen", "between"): _between,
    ("anwendungen", "improper"): _improper,
    ("anwendungen", "volume"): _rotation("volume"),
    ("anwendungen", "arc"): _arc,
    ("anwendungen", "surface"): _rotation("surface"),
}
