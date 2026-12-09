#!/usr/bin/env python3
"""Tests für die Szenen epsilon_delta und riemann: python3 tests/tests_anim_neu.py
Läuft headless (QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg); Rendering nur in niedrigster Qualität."""
import importlib.util, os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen"); os.environ.setdefault("MPLBACKEND", "Agg")
D = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
spec = importlib.util.spec_from_file_location("anakit", D + "/__init__.py", submodule_search_locations=[D])
m = importlib.util.module_from_spec(spec); sys.modules["anakit"] = m; spec.loader.exec_module(m)
from anakit import anim
from anakit.anim import AnimationJob, build_job
from anakit import grafik
from anakit.grafik import anim_epsilon_delta as ed, anim_riemann as rm
from anakit.grafik.plots import _Fn

def raises(exc, fn, *a, **k):
    try: fn(*a, **k)
    except exc: return True
    return False

# (a) Registrierung und Aufträge
for s in ("epsilon_delta", "riemann"):
    assert s in anim.SCENES and s in anim.SCENE_NAMES and s in anim._EXPECTED
je = build_job("epsilon_delta", "(x^2-1)/(x-1)", x0=1, hs=[1, 0.5, 0.1])
jr = build_job("riemann", "x^2", a=1, b=2, n=4)
for j in (je, jr): assert AnimationJob.from_json(j.to_json()) == j
assert (jr.a, jr.b, jr.n) == (1.0, 2.0, 4) and jr.xlim[0] < 1 and jr.xlim[1] > 2
assert raises(ValueError, build_job, "epsilon_delta", "x^2")                  # x0 fehlt
assert raises(ValueError, build_job, "epsilon_delta", "1/x", x0=0)            # kein Grenzwert
assert raises(ValueError, build_job, "riemann", "x^2")                        # a, b fehlen
assert raises(ValueError, build_job, "riemann", "x^2", a=2, b=1)
assert raises(ValueError, build_job, "riemann", "x^2", a=1, b=2, n=0)

# (b) Rechnung: Werte wie Folie SW8 (x² auf [1, 2]: Obersumme n = 4 -> 87/32, Untersumme 63/32)
fn = _Fn("x^2")
u, o = rm.sums(fn, 1, 2, 4)
assert abs(u - 63 / 32) < 1e-9 and abs(o - 87 / 32) < 1e-9, (u, o)
assert abs(rm.integral(fn, 1, 2) - 7 / 3) < 1e-6
assert rm.steps(4) == [4, 8, 16, 32]
u2, o2 = rm.sums(fn, 1, 2, 32)
assert u < u2 < 7 / 3 < o2 < o
g = _Fn("(x^2-1)/(x-1)")
L = ed.limit_value(g, 1.0)
assert abs(L - 2) < 1e-4
for eps in (1, 0.1):                  # hier |f(x) − 2| = |x − 1|, also δ = ε
    assert abs(ed.delta_for(g, 1.0, L, eps) - 0.98 * eps) < 5e-3, eps

# (c) Szenen headless durchlaufen: Teilanimationen und Objekte zählen
def run(job):
    os.environ["ANAKIT_JOB"] = job.to_json()
    cls = anim._build_scenes()[job.scene]
    count = {"play": 0, "wait": 0}
    class Probe(cls):
        def play(self, *a, **k): count["play"] += 1; self.add(*[getattr(x, "mobject", x) for x in a])
        def wait(self, *a, **k): count["wait"] += 1
    s = Probe(); s.setup(); s.construct()
    return count, len(s.mobjects)

ok, why = anim.manim_available()
if ok:
    for j, lo in ((je, 8), (jr, 8)):
        c, objs = run(j)
        assert lo <= c["play"] <= anim._EXPECTED[j.scene] + 2 * len(j.hs), (j.scene, c)
        assert objs >= 5, (j.scene, objs)
        print(j.scene, "Schritte", c, "Objekte", objs)
    for j in (je, jr):
        p = anim.render(j.__class__.from_json(j.to_json()))
        assert os.path.exists(p) and os.path.getsize(p) > 0, p
        print("Rendering ok:", anim.engine(), p)
else:
    print("Szenen/Rendering übersprungen:", why)
print("alle Tests bestanden")

# SW13: numerische Integration
from anakit.grafik import anim_numint as ni
for s in ("rectangle_rule", "trapezoid_rule", "simpson_rule", "monte_carlo"):
    assert s in anim.SCENES and s in anim._EXPECTED and build_job(s, "sqrt(x)", a=0, b=1, n=4).scene == s
assert raises(ValueError, build_job, "simpson_rule", "x^2", a=0, b=1, n=3)      # n ungerade
assert raises(ValueError, build_job, "monte_carlo", "x-1", a=0, b=2, n=100)     # f < 0
assert raises(ValueError, build_job, "trapezoid_rule", "x^2", a=1, b=0, n=4)
assert ni.steps(4) == [4, 8, 16, 32] and ni.batches(400)[-1] == 400 and ni.batches(400)[0] >= 1
print("SW13-Szenen ok")
