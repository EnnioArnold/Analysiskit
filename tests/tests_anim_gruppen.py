#!/usr/bin/env python3
"""Tests für die Animationsaufträge aus Ergebnissen (SW7–13): python3 tests/tests_anim_gruppen.py
Rechnet jede Aufgabe wie die App und prüft den Auftrag; mit --render auch ein Video je Szene."""
import importlib.util, os, sys, tempfile
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen"); os.environ.setdefault("MPLBACKEND", "Agg")
D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
spec = importlib.util.spec_from_file_location("anakit", D + "/__init__.py", submodule_search_locations=[D])
m = importlib.util.module_from_spec(spec); sys.modules["anakit"] = m; spec.loader.exec_module(m)
from anakit.app import anakit_qt as A
from anakit.grafik import anim
from anakit.grafik.plots import _pretty
import sympy as sp

# Exponenten: die schliessende Klammer bleibt erhalten
assert _pretty(sp.sympify("2*x*cos(x**2)")) == "2·x·cos(x²)"
assert _pretty(sp.sympify("sqrt(1-x**2)")) == "√(1 − x²)"
assert _pretty(sp.sympify("x**(-2)")) == "x⁻²"

CASES = [  # (Seite, Eingabe, erwartete Szene)
    ("steigung", {"method": "line", "p1x": "-1", "p1y": "2", "p2x": "3", "p2y": "-1"}, "line_two_points"),
    ("numerik", {"action": "numdiff", "f": "sin(x)", "x0": "1", "kind": "zentral"}, "numdiff"),
    ("numerik", {"action": "errtab", "f": "exp(x)", "x0": "1", "kind": "vorwaerts"}, "diff_error"),
    ("optimierung", {"f": "r^2*pi*h", "constraint": "R^2 = r^2 + (h/2)^2", "eliminate": "r^2", "var": "h",
                     "a": "0", "b": "2R", "goal": "max"}, "optimum"),
    ("hoeher", {"action": "basics", "f": "x^3-3x"}, "curve_analysis"),
    ("hoeher", {"action": "higher", "f": "x^4", "x0": "0"}, "taylor"),
    ("integral", {"action": "limit", "f": "x^2", "a": "0", "b": "2"}, "riemann"),
    ("integral", {"action": "ftc", "f": "x^2", "a": "0", "b": "2"}, "area_function"),
    ("hauptsatz", {"action": "area", "f": "x^2-1", "a": "0"}, "area_function"),
    ("hauptsatz", {"action": "ftc", "f": "x^2", "a": "0", "b": "2"}, "area_function"),
    ("hauptsatz", {"action": "anti", "f": "2*x"}, "antiderivative"),
    ("hauptsatz", {"action": "props", "f": "x^2", "a": "0", "b": "3", "c": "1"}, "integral_props"),
    ("substitution", {"action": "u", "f": "2*x*cos(x^2)", "u": "x^2", "a": "0", "b": "1"}, "substitution"),
    ("substitution", {"action": "x", "f": "sqrt(1-x^2)", "x_of_t": "sin(t)", "a": "0", "b": "1",
                      "ta": "0", "tb": "pi/2"}, "substitution"),
    ("partiell", {"action": "parts", "f": "x*exp(x)", "u": "x", "a": "0", "b": "1"}, "parts"),
    ("partiell", {"action": "cycle", "f": "sin(x)^2"}, "antiderivative"),
    ("partiell", {"action": "rec", "n": "3"}, "recursion"),
    ("anwendungen", {"action": "between", "f": "x^3", "g": "x", "a": "-1", "b": "1"}, "area_between"),
    ("anwendungen", {"action": "improper", "f": "1/x^2", "a": "1", "b": "oo"}, "improper"),
    ("anwendungen", {"action": "improper", "f": "exp(-x^2)", "a": "-oo", "b": "oo"}, "improper"),
    ("anwendungen", {"action": "improper", "f": "1/sqrt(x)", "a": "0", "b": "1"}, "improper"),
    ("anwendungen", {"action": "volume", "f": "sqrt(x)", "a": "0", "b": "4", "axis": "x"}, "volume"),
    ("anwendungen", {"action": "volume", "f": "x^2", "a": "0", "b": "2", "axis": "y"}, "volume"),
    ("anwendungen", {"action": "arc", "f": "x^(3/2)", "a": "0", "b": "4"}, "arc_length"),
    ("anwendungen", {"action": "surface", "f": "x", "a": "0", "b": "1", "axis": "x"}, "surface"),
]

render = "--render" in sys.argv
done = set()
for page, p, want in CASES:
    p = dict(A.DEFAULTS.get(page, {}), **p)
    res = A.calc(page, p)
    job = A.anim_job_for(page, p, res, next(iter(A.ANIM_SCENES[page].values())), "low")
    assert getattr(job, "scene", None) == want, (page, p, job)
    assert anim.AnimationJob.from_json(job.to_json()) == job, want
    if render and want not in done:
        done.add(want)
        path = A.anim_render(job, tempfile.mkdtemp(prefix="anakit-"), lambda *a: None)
        assert os.path.getsize(path) > 0, want

# Werte aus dem Ergebnis, nicht neu gerechnet
p = dict(A.DEFAULTS["anwendungen"], action="between", f="x^3", g="x", a="-1", b="1")
ex = A.anim_job_for("anwendungen", p, A.calc("anwendungen", p), "area_between", "low").extra
assert abs(ex["area"] - 0.5) < 1e-12 and [round(v[3], 6) for v in ex["pieces"]] == [0.25, -0.25]
p = dict(A.DEFAULTS["optimierung"], **CASES[3][1])
ex = A.anim_job_for("optimierung", p, A.calc("optimierung", p), "optimum", "low").extra
assert ex["params"] == "R = 1" and abs(ex["best"] - 2 / 3 ** 0.5) < 1e-9

# Ohne Grenzen kein Flächenvergleich, sondern ein Satz
p = dict(A.DEFAULTS["substitution"], action="u", f="2*x*cos(x^2)", u="x^2", a="", b="")
assert isinstance(A.anim_job_for("substitution", p, A.calc("substitution", p), "substitution", "low"), str)
# Szene passt nicht zur Aufgabe
p = dict(A.DEFAULTS["integral"], action="sums", f="x^2", a="0", b="2", n="4")
assert isinstance(A.anim_job_for("integral", p, A.calc("integral", p), "area_function", "low"), str)

print(f"alle Tests bestanden ({len(CASES)} Aufgaben" + (f", {len(done)} Videos)" if render else ")"))
