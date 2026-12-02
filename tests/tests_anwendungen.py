#!/usr/bin/env python3
"""Tests für anakit.anwendungen (SW11: Fläche zwischen Graphen, SW12: Rotation und Bogenlänge). Aufruf: python3 tests/tests_anwendungen.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(HERE, "..", "..", "pkg"), os.path.join(HERE, "..", "..")):
    if os.path.isdir(os.path.join(cand, "anakit")):
        sys.path.insert(0, os.path.abspath(cand))
        break

import matplotlib
matplotlib.use("agg")
import sympy as sp

from anakit.anwendungen import area_between, arc_length, rotation_volume, surface_area
from anakit.plots import plot_area_between, plot_rotation

FAILS = []
R = sp.Rational


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FEHLER:", msg)


def raises(fn, text):
    try:
        fn()
        check(False, f"{text}: hätte ValueError geben müssen")
    except ValueError:
        pass


print("Fläche zwischen zwei Funktionen (Folie SW11, Seite 18)")
r = area_between("x^3-4x", "x^2+2x")
check(r.points == [-2, 0, 3], "Schnittpunkte −2, 0, 3")
check([p[3] for p in r.pieces] == [R(16, 3), -R(63, 4)], "Teilintegrale 16/3 und −63/4")
check(r.area == R(253, 12), "A = 16/3 + 63/4 = 253/12")
check(r.oriented == -R(125, 12), "orientiert 16/3 − 63/4")
check(area_between("x^3-4x", "x^2+2x", -2, 3).area == R(253, 12), "mit Grenzen dasselbe")

print("Weitere Fälle")
check(area_between("x^2-1").area == R(4, 3), "Fläche zur x-Achse zwischen den Nullstellen")
check(area_between("x", 0, -1, 2).area == R(5, 2) and area_between("x", 0, -1, 2).oriented == R(3, 2), "∫|x| = 5/2")
check(area_between("sin(x)", 0, 0, "2*pi").area == 4 and area_between("sin(x)", 0, 0, "2*pi").oriented == 0,
      "sin: Fläche 4, orientiert 0")
check(sp.simplify(area_between("cos(x)", "sin(x)", 0, "pi").area - 2 * sp.sqrt(2)) == 0, "cos/sin auf [0, π]")
raises(lambda: area_between("x", "x"), "f = g")
raises(lambda: area_between("x^2+1"), "keine Schnittpunkte")
raises(lambda: area_between("x", 0, 1), "nur eine Grenze")
raises(lambda: area_between("x", 0, 2, 1), "a ≥ b")

print("SW12: Volumen, Bogenlänge, Mantelfläche (Werte von Hand/Geometrie nachgerechnet)")
pi, sq = sp.pi, sp.sqrt
check(rotation_volume("x", 0, 1).value == pi / 3, "Kegel: V = π/3")
check(sp.simplify(rotation_volume("sqrt(1-x^2)", -1, 1).value - 4 * pi / 3) == 0, "Kugel: V = 4π/3")
check(rotation_volume("x^2", 0, 2, "y").value == 8 * pi, "Paraboloid um y: π ∫ y dy = 8π")
check(rotation_volume("x^2", 1, 2, "y").value == 15 * pi / 2, "Parabel 1..2 um y: π ∫ x²·2x dx = 15π/2")
check(sp.simplify(rotation_volume("sin(x)", 0, "pi").value - pi ** 2 / 2) == 0, "sin um x: π²/2")
check(arc_length("x", 0, 1).value == sq(2), "Strecke: √2")
check(sp.simplify(arc_length("2/3 x^(3/2)", 0, 3).value - R(14, 3)) == 0, "Neilsche Parabel: 14/3")
check(sp.simplify(arc_length("cosh(x)", 0, 1).value - sp.sinh(1)) == 0, "Kettenlinie: sinh 1")
sin_s = arc_length("sin(x)", 0, "pi")
check(sin_s.exact is None and abs(float(sin_s.value) - 3.8201977890) < 1e-8, "sin: numerisch 3.8202")
check(abs(float(arc_length("sqrt(1-x^2)", -1, 1).value) - float(pi)) < 1e-6, "Halbkreis: π")
check(surface_area("x", 0, 1).value == pi * sq(2), "Kegelmantel: π√2")
check(sp.simplify(surface_area("sqrt(1-x^2)", -1, 1).value - 4 * pi) == 0, "Kugeloberfläche: 4π")
check(sp.simplify(surface_area("x^2", 0, 1, "y").value - pi * (5 * sq(5) - 1) / 6) == 0, "Paraboloid-Mantel: π(5√5 − 1)/6")
raises(lambda: rotation_volume("x", 1, 0), "a ≥ b")
raises(lambda: rotation_volume("x", 0, 1, "z"), "falsche Achse")
raises(lambda: rotation_volume("x^2", -1, 1, "y"), "a < 0 bei y-Achse")
raises(lambda: rotation_volume("x^2-2x", 0, 3, "y"), "nicht monoton bei y")
raises(lambda: arc_length("abs(x)", -1, 1), "Knick im Innern")
raises(lambda: surface_area("x", -1, 1, "y"), "a < 0 beim Mantel")

print("Zeichnung und Anzeige")
for args, kw in ((("x", 0, 1), {}), (("sqrt(1-x^2)", -1, 1), {}), (("x^2", 0, 2, "y"), {}),
                 (("sin(x)", 0, "pi"), {"arc": True})):
    check(plot_rotation(*args, **kw) is not None, f"plot_rotation {args}")
check(all(fn("x^2", 0, 1).figure() is not None and repr(fn("x^2", 0, 1)) and fn("x^2", 0, 1)._repr_html_()
          for fn in (rotation_volume, arc_length, surface_area)), "figure und Anzeige SW12")
check(plot_area_between("x^3-4x", "x^2+2x") is not None and plot_area_between("x^2-1") is not None, "plot_area_between")
check(r.figure() is not None and repr(r) and r._repr_html_() and r.latex(), "Anzeige")

if FAILS:
    print(f"\n{len(FAILS)} Fehler")
    sys.exit(1)
print("\nalles ok")
