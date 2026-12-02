#!/usr/bin/env python3
"""Tests für anakit.partiell (Semesterwoche 11). Aufruf: python3 tests/tests_partiell.py"""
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

from anakit.partiell import by_parts, by_parts_cycle, parts_recursion
from anakit.core import x

FAILS = []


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


print("Folien SW11")
check(gleich(by_parts("x e^x").F, (x - 1) * sp.exp(x)), "Bsp 1: (x − 1)eˣ")
r2 = by_parts("x^2 cos(x)")
check(gleich(r2.F, (x ** 2 - 2) * sp.sin(x) + 2 * x * sp.cos(x)) and len(r2.rounds) == 2, "Bsp 2: zwei Durchgänge")
check(r2.rounds[0][:2] == (x ** 2, sp.cos(x)), "Bsp 2: u₁ = x², v₁' = cos x")
check(gleich(by_parts_cycle("cos(x)^2").F, (x + sp.sin(x) * sp.cos(x)) / 2), "Bsp 3: ½(x + sin x cos x)")
check(gleich(by_parts("ln(x)").F, x * (sp.log(x) - 1)), "Bsp 4: x(ln x − 1)")
r5 = by_parts("ln(x)", a=1, b=5)
check(gleich(r5.value, 5 * sp.log(5) - 4), "Bsp 5: 5 ln 5 − 4")
pr = parts_recursion(3)
check(gleich(pr.values[1], (x - 1) * sp.exp(x)) and gleich(pr.values[2], (x ** 2 - 2 * x + 2) * sp.exp(x))
      and gleich(pr.values[3], (x ** 3 - 3 * x ** 2 + 6 * x - 6) * sp.exp(x)), "Bsp 6: I₁ bis I₃")

print("Weitere Fälle")
check(gleich(by_parts_cycle("sin(x)^2").F, (x - sp.sin(x) * sp.cos(x)) / 2), "sin²")
check(gleich(by_parts("x e^x", u="x").F, (x - 1) * sp.exp(x)), "u vorgegeben")
check(gleich(by_parts("atan(x)").F, x * sp.atan(x) - sp.log(x ** 2 + 1) / 2), "arctan")
check(by_parts("x e^x", a=0, b=1).value == 1, "∫₀¹ x eˣ = 1")
check(gleich(by_parts("x^2 cos(x)", a=0, b="pi").value, -2 * sp.pi), "∫₀^π x² cos x = −2π")
raises(lambda: by_parts("x", a=0), "nur eine Grenze")
raises(lambda: by_parts_cycle("x^2"), "nicht unterstützter Zyklus")
raises(lambda: parts_recursion(-1), "n < 0")
raises(lambda: by_parts("sin(x)cos(x)"), "keine Aufteilung")

print("Anzeige")
check(all(repr(r) and r._repr_html_() and r.latex() for r in (r2, r5, pr, by_parts_cycle("cos(x)^2"))), "Anzeige")
check(r5.figure() is not None and parts_recursion(2).figure() is not None, "Zeichnungen")
raises(lambda: r2.figure(), "figure ohne Grenzen")

if FAILS:
    print(f"\n{len(FAILS)} Fehler")
    sys.exit(1)
print("\nalles ok")
