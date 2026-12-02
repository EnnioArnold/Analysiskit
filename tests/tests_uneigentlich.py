#!/usr/bin/env python3
"""Tests für anakit.uneigentlich (Semesterwoche 11). Aufruf: python3 tests/tests_uneigentlich.py"""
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

from anakit.uneigentlich import improper_integral
from anakit.plots import plot_improper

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


print("Folien SW11")
r1 = improper_integral("1/x^3", 1, "oo")
check(r1.converges and r1.value == R(1, 2), "Bsp 1: konvergent, 1/2")
check(r1.parts[0][1] == R(1, 2) * (1 - 1 / sp.Symbol("b", real=True) ** 2) or sp.simplify(r1.parts[0][1] - R(1, 2) * (1 - 1 / sp.Symbol("b", real=True) ** 2)) == 0, "Bsp 1: I_b = ½(1 − 1/b²)")
r2 = improper_integral("1/x", 1, "oo")
check(not r2.converges and r2.value == sp.oo, "Bsp 2: divergent, ∞")
r3 = improper_integral("1/sqrt(1-x)", 0, 1)
check(r3.converges and r3.value == 2 and r3.kind == "Polstelle", "Bsp 3: Polstelle, 2")

print("Notizen und weitere Fälle")
check(improper_integral("x^2 e^x", "-oo", 1).value == sp.E, "∫_{−∞}^1 x² eˣ dx = e")
check(improper_integral("1/(1+x^2)", "-oo", "oo").value == sp.pi, "beide Grenzen unendlich: π")
check(not improper_integral("x", "-oo", "oo").converges, "∫ x dx divergiert")
check(improper_integral("1/x", 0, 1).value == sp.oo, "∫₀¹ 1/x divergiert")
check(improper_integral("1/sqrt(x)", 0, 1).value == 2, "Polstelle unten: 2")
check(improper_integral("1/x", "-oo", -1).value == -sp.oo, "ln|x| bei negativen x: −∞")
check(improper_integral("sin(x)", 0, "oo").value is None, "kein Grenzwert")
raises(lambda: improper_integral("x^2", 0, 1), "kein uneigentliches Integral")
raises(lambda: improper_integral("1/x^2", -1, 1), "Pol im Innern")
raises(lambda: improper_integral("1/x", 2, 1), "a ≥ b")

print("Anzeige")
check(repr(r1) and r1._repr_html_() and r1.latex(), "Anzeige")
check(all(plot_improper(*a) is not None for a in (("1/x^3", 1, "oo"), ("1/sqrt(1-x)", 0, 1), ("1/(1+x^2)", "-oo", "oo"),
                                                   ("exp(x)", "-oo", 0))), "plot_improper")

if FAILS:
    print(f"\n{len(FAILS)} Fehler")
    sys.exit(1)
print("\nalles ok")
