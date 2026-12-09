#!/usr/bin/env python3
"""Tests für anakit.numint (Semesterwoche 13). Aufruf: python3 tests/tests_numint.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(HERE, "..", "..", "pkg"), os.path.join(HERE, "..", "..")):
    if os.path.isdir(os.path.join(cand, "anakit")):
        sys.path.insert(0, os.path.abspath(cand))
        break

import matplotlib
matplotlib.use("agg")

from anakit.numint import monte_carlo, quadrature
from anakit.plots import plot_monte_carlo, plot_quadrature

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("  FEHLER:", msg)


def raises(fn, text):
    try:
        fn()
    except ValueError:
        return
    check(False, f"{text}: ValueError erwartet")


F = "(1-exp(-x))/x"
# Notizen: Trapez n = 10 → Σ₁ ≈ 1.064, Σ₂ ≈ 4.695, A ≈ 0.52
t = quadrature(F, 1, 2, 10, "trapez")
check(abs(t.sums["Σ₁"] - 1.064) < 1e-3 and abs(t.sums["Σ₂"] - 4.695) < 1e-3, "Trapez: Teilsummen")
check(abs(t.value - 0.52276) < 1e-5 and t.h == 0.1, "Trapez: 0.52")
# Notizen: Simpson 4 Doppelstreifen → Σ₂ ≈ 2.088, Σ₃ ≈ 1.56, A ≈ 0.522
s = quadrature(F, 1, 2, 8, "simpson")
check(abs(s.sums["Σ₂"] - 2.088) < 2e-3 and abs(s.sums["Σ₃"] - 1.56) < 1e-3, "Simpson: Teilsummen")
check(abs(s.value - 0.5226638) < 1e-6 and s.error < 1e-6, "Simpson: 0.522")
# Notizen: Bogenlänge cos auf [0, π/2], 5 Doppelstreifen → 1.908
check(abs(quadrature("sqrt(1+sin(x)^2)", 0, "pi/2", 10, "simpson").value - 1.9101) < 1e-4, "Bogenlänge cos")
# Rechteckregel: h (y₁ + … + y_n); x auf [0, 1], n = 4 → (1+2+3+4)/16 = 0.625
check(abs(quadrature("x", 0, 1, 4, "rechteck").value - 0.625) < 1e-12, "Rechteck: 0.625")
# Trapez exakt für Geraden, Simpson exakt für Polynome bis Grad 3
check(abs(quadrature("3x+1", 0, 2, 1, "trapez").value - 8) < 1e-12, "Trapez exakt für Geraden")
check(abs(quadrature("x^3", 0, 2, 2, "simpson").value - 4) < 1e-12, "Simpson exakt für x³")
# Fehlerordnung: doppeltes n → Trapezfehler ≈ /4, Simpsonfehler ≈ /16
e1, e2 = (quadrature("exp(x)", 0, 1, n, "trapez").error for n in (8, 16))
check(3.9 < e1 / e2 < 4.1, "Trapez O(h²)")
e1, e2 = (quadrature("exp(x)", 0, 1, n, "simpson").error for n in (8, 16))
check(15.5 < e1 / e2 < 16.5, "Simpson O(h⁴)")
# Fehlerfälle
raises(lambda: quadrature("x", 0, 1, 3, "simpson"), "Simpson n ungerade")
raises(lambda: quadrature("x", 1, 0, 4), "a > b")
raises(lambda: quadrature("x", 0, 1, 4, "foo"), "unbekannte Regel")
raises(lambda: quadrature("1/x", 0, 1, 4), "Pol am Rand")
raises(lambda: monte_carlo("x-1", 0, 2), "f < 0")
# Monte Carlo: wiederholbar mit seed, nahe am Integral
m = monte_carlo("sqrt(x)", 0, 1, 20000)
check(abs(m.value - 2 / 3) < 0.015 and m.value == monte_carlo("sqrt(x)", 0, 1, 20000).value, "Monte Carlo")
check(m.hits == sum(h for *_, h in m.points), "Monte Carlo: Treffer")
# Anzeige und Zeichnungen
check(repr(s) and s._repr_html_() and s.latex() and repr(m), "Anzeige")
check(repr(quadrature("x^2", 0, 1, 100)), "lange Tabelle gekürzt")
check(all(quadrature(F, 1, 2, 8, r).figure() is not None for r in ("rechteck", "trapez", "simpson")), "figure")
check(plot_quadrature("sin(x)", 0, "pi", 6, "simpson", dark=True) is not None, "plot_quadrature")
check(plot_monte_carlo("x^2", 0, 1, m.points, 1.05) is not None and m.figure() is not None, "plot_monte_carlo")

if FAILS:
    print(f"\n{len(FAILS)} Fehler")
    sys.exit(1)
print("\nalles ok")
