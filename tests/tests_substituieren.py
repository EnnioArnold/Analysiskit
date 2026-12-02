#!/usr/bin/env python3
"""Tests für anakit.substituieren (Semesterwoche 10). Aufruf: python3 tests/tests_substituieren.py"""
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

from anakit.substituieren import substitution, substitution_inverse
from anakit.plots import plot_substitution
from anakit.core import x

FAILS = []
R = sp.Rational


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FEHLER:", msg)


def gleich(a, b):
    return sp.simplify(a - b) == 0


def raises(fn, text):
    try:
        fn()
        check(False, f"{text}: hätte ValueError geben müssen")
    except ValueError:
        pass


print("Folien SW10")
check(gleich(substitution("x cos(x^2)", "x^2").F, sp.sin(x ** 2) / 2), "Bsp 1: ½ sin(x²)")
r = substitution("x sqrt(1+x^2)", "1+x^2", 0, 1)
check(r.limits_u == (1, 2) and gleich(r.value, (sp.sqrt(8) - 1) / 3), "Bsp 2a: u(0)=1, u(1)=2, (√8 − 1)/3")
check(gleich(substitution("x sqrt(1+x^2)", "1+x^2").F, sp.sqrt(1 + x ** 2) ** 3 / 3), "Bsp 2b: ⅓ √(1+x²)³")
check(gleich(substitution("(2x-3)^6", "2x-3").F, (2 * x - 3) ** 7 / 14), "Bsp 3: (2x−3)⁷/14")
check(gleich(substitution("e^x/(e^x+5)", "e^x+5").F, sp.log(sp.exp(x) + 5)), "Bsp 4: ln(eˣ+5)")
q = substitution_inverse("sqrt(1-x^2)", "sin(t)", 0, 1, (0, "pi/2"))
check(gleich(q.value, sp.pi / 4), "Bsp 5: π/4")
check(any(s.rule == "Produktregel" for s in q.steps), "Bsp 5: Rechentrick cos²")

print("Notizen SW10")
check(substitution("x(x^2+1)^3", "x^2+1", 0, 2).value == 78 and substitution("x(x^2+1)^3", "x^2+1", 0, 2).limits_u == (1, 5), "625/8 − 1/8 = 78")
check(gleich(substitution("cos(x)/(1+4sin(x)^2)", "sin(x)", 0, "pi/3").value, sp.pi / 6), "½ arctan(√3) = π/6")
check(gleich(substitution("cos(x)/(1+4sin(x)^2)", "sin(x)").F, sp.atan(2 * sp.sin(x)) / 2), "½ arctan(2 sin x)")
check(gleich(substitution("sin(2x+3)", "2x+3").F, -sp.cos(2 * x + 3) / 2), "−½ cos(2x+3)")
check(substitution("sin(2x)^5 cos(2x)", "sin(2x)", 0, "pi/8").value == R(1, 96), "1/96")

print("Fehlerfälle")
raises(lambda: substitution("x", "5"), "u ohne x")
raises(lambda: substitution("x", "x^2", 0), "nur eine Grenze")
raises(lambda: substitution("cos(x)", "x^2"), "Substitution passt nicht")
raises(lambda: substitution_inverse("sqrt(1-x^2)", "sin(t)", 0, 1, (0, 1)), "falsche t-Grenzen")

print("Zeichnung und Anzeige")
check(plot_substitution("x sqrt(1+x^2)", "1+x^2", 0, 1) is not None, "plot_substitution")
check(r.figure() is not None and "I =" in repr(r) and r._repr_html_() and r.latex(), "Anzeige")
raises(lambda: substitution("x cos(x^2)", "x^2").figure(), "figure ohne Grenzen")

if FAILS:
    print(f"\n{len(FAILS)} Fehler")
    sys.exit(1)
print("\nalles ok")
