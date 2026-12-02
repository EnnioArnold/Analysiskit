#!/usr/bin/env python3
"""Tests für anakit.anwendungen (SW11: Fläche zwischen Graphen). Aufruf: python3 tests/tests_anwendungen.py"""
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

from anakit.anwendungen import area_between
from anakit.plots import plot_area_between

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

print("Zeichnung und Anzeige")
check(plot_area_between("x^3-4x", "x^2+2x") is not None and plot_area_between("x^2-1") is not None, "plot_area_between")
check(r.figure() is not None and repr(r) and r._repr_html_() and r.latex(), "Anzeige")

if FAILS:
    print(f"\n{len(FAILS)} Fehler")
    sys.exit(1)
print("\nalles ok")
