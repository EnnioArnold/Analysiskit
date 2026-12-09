#!/usr/bin/env python3
"""
Die Rechenaufgaben aus den Folien der Semesterwochen 1 bis 8.

Die Aufgaben stehen hier als Daten, nicht als fertige Antworten. Du holst
dir eine Aufgabe, rechnest selbst und vergleichst — das ist der Zweck.
`loese(...)` rechnet sie durch, wenn du kontrollieren willst.

    from anakit.exercises import aufgabe, liste, loese

    liste("SW2")              # was es gibt
    a = aufgabe("SW2.3a")     # die Daten
    loese("SW2.3a")           # mit Rechenweg

Aufgabenschlüssel folgen der Reihenfolge der Folien: `SW1.3` ist das dritte
Beispiel von Semesterwoche 1, `SW2.5b` die zweite Teilaufgabe des fünften
Beispiels in Semesterwoche 2. Die Aufgaben aus Papula und Hughes-Hallet
kennt dieses Paket nicht — sie stehen nur als Leseliste (`SW1.DIY` usw.)
mit den Seitenzahlen von den Folien.

SW5 und SW6 haben auf den Folien keine ausgerechneten Beispiele. SW5.1 bis
SW5.4 stammen aus den Notebooks der Vorlesung (newton.ipynb,
Ableitungsfunktion.ipynb); alle anderen Aufgaben dieser beiden Wochen sind
eigene Beispiele zum Stoff, im Titel mit „(eigenes Beispiel)“ gekennzeichnet.
Ihre Ergebnisse sind in tests/ nachgerechnet.

SW7 und SW8 stützen sich auf die Folien und die Notizen aus dem Unterricht
(SW7: Kurvendiskussion, MacLaurin/Taylor, Zylinder in Kugel, Holzstück, Zaun an
der Wand; SW8: Rechtecksummen, Grenzwert der Obersumme, Faulhaber, Hauptsatz als
Ausblick). Was nicht auf den Folien steht, trägt „(eigenes Beispiel)“ im Titel.

SW9 (Unbestimmtes Integral, Hauptsatz) hat auf den Folien keine ausgerechneten
Beispiele: alle Aufgaben dieser Woche sind eigene Beispiele und in tests/
nachgerechnet.

SW10 (Substitution) stützt sich auf die Folien (Beispiele 1 bis 5) und die Notizen aus dem
Unterricht (SW10.6 bis SW10.9). SW11 (partielle Integration, uneigentliche Integrale, Fläche
zwischen zwei Funktionen) stützt sich auf die Folien (SW11.1 bis SW11.10) und die Notizen (SW11.11).
SW12 (Flächeninhalt, Rotationskörper, Bogenlänge, Mantelfläche): die Folien nennen nur Themen und
Papula-Seiten, alle Aufgaben sind eigene Beispiele und in tests/ nachgerechnet.
SW13 (numerische Integration) stützt sich auf die Notizen aus dem Unterricht (SW13.1 bis SW13.4).
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field

from ..rechnen.render import Result, Step

__all__ = ["Exercise", "Reading", "EXERCISES", "aufgabe", "liste", "loese",
           "loese_alle", "TripleProductResult"]


# ==========================================================================
# Datenstruktur
# ==========================================================================

def _zeige(value) -> str:
    """Eine Angabe lesbar: Punkte als (x/y), Optionen als name=wert."""
    if isinstance(value, tuple) and len(value) == 2:
        return f"({value[0]}/{value[1]})".replace("-", "−")
    if isinstance(value, dict):
        return ", ".join(f"{k} = {v}" for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return "; ".join(str(v) for v in value)
    return str(value)


@dataclass
class Exercise:
    """Eine Aufgabe mit ihren Daten und dem passenden Verfahren."""
    key: str
    week: str
    title: str
    task: str
    data: dict = field(default_factory=dict)
    method: str = ""
    note: str = ""

    def __repr__(self) -> str:
        lines = [f"{self.key} — {self.title}", f"  {self.task}"]
        for name, value in self.data.items():
            lines.append(f"  {name} = {_zeige(value)}")
        if self.note:
            lines.append(f"  Hinweis: {self.note}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        import html
        rows = "".join(
            f"<div style='font-family:SF Mono,Menlo,Consolas,monospace;font-size:13px'>"
            f"{html.escape(str(name))} = {html.escape(_zeige(value))}</div>"
            for name, value in self.data.items())
        note = (f"<p style='color:#86868b;font-size:12px'>"
                f"{html.escape(self.note)}</p>" if self.note else "")
        return (
            "<div style=\"font-family:-apple-system,BlinkMacSystemFont,"
            "'Segoe UI',Helvetica,sans-serif\">"
            f"<p style='font-weight:600;margin:0'>{html.escape(self.key)} — "
            f"{html.escape(self.title)}</p>"
            f"<p style='color:#6e6e73;font-size:13px;margin:2px 0 10px'>"
            f"{html.escape(self.task)}</p>" + rows + note + "</div>")


@dataclass
class Reading(Exercise):
    """
    Verweisliste „Do It Yourself“ einer Woche: Theorie und Übungen aus
    Papula und Hughes-Hallet. Ohne Lösung — die Aufgaben stehen im Buch.
    `data` hat die Einträge „Theorie“ und „Übungen“ (Listen von Texten).
    """
    method: str = "lektuere"

    def __repr__(self) -> str:
        lines = [f"{self.key} — {self.title}", f"  {self.task}"]
        for name, items in self.data.items():
            lines.append(f"  {name}:")
            lines += [f"    • {item}" for item in items]
        if self.note:
            lines.append(f"  Hinweis: {self.note}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        import html
        blocks = []
        for name, items in self.data.items():
            lis = "".join(f"<li>{html.escape(i)}</li>" for i in items)
            blocks.append(f"<p style='font-weight:600;font-size:13px;margin:10px 0 2px'>"
                          f"{html.escape(name)}</p><ul style='margin:0;font-size:13px'>"
                          f"{lis}</ul>")
        note = (f"<p style='color:#86868b;font-size:12px'>{html.escape(self.note)}</p>"
                if self.note else "")
        return (
            "<div style=\"font-family:-apple-system,BlinkMacSystemFont,"
            "'Segoe UI',Helvetica,sans-serif\">"
            f"<p style='font-weight:600;margin:0'>{html.escape(self.key)} — "
            f"{html.escape(self.title)}</p>"
            f"<p style='color:#6e6e73;font-size:13px;margin:2px 0 0'>"
            f"{html.escape(self.task)}</p>" + "".join(blocks) + note + "</div>")


class Liste(list):
    """Liste von Aufgabenschlüsseln, die sich mit Titel anzeigt."""

    def __repr__(self) -> str:
        if not self:
            return "(keine Aufgaben)"
        w = max(len(k) for k in self)
        return "\n".join(f"{k:<{w}}  {EXERCISES[k].title}" for k in self)

    def _repr_html_(self) -> str:
        import html
        rows = "".join(
            f"<tr><td style='padding:2px 14px 2px 0;font-family:SF Mono,Menlo,"
            f"Consolas,monospace;font-size:13px'>{html.escape(k)}</td>"
            f"<td style='font-size:13px'>{html.escape(EXERCISES[k].title)}</td></tr>"
            for k in self)
        return (
            "<table style=\"font-family:-apple-system,BlinkMacSystemFont,"
            f"'Segoe UI',Helvetica,sans-serif;border-collapse:collapse\">{rows}</table>")


EXERCISES: dict[str, Exercise] = {}


def _add(ex: Exercise):
    if ex.key in EXERCISES:
        raise ValueError(f"Doppelter Aufgabenschlüssel {ex.key}")
    EXERCISES[ex.key] = ex


def _ex(key, title, task, data, method, note=""):
    _add(Exercise(key, key.split(".")[0], title, task, data, method, note))


# ==========================================================================
# Die Sammlung
# ==========================================================================

# -- Semesterwoche 1: Sekanten und Tangenten --------------------------------

_ex("SW1.1", "Steigung einer Geraden",
    "Steigung der Geraden durch die Punkte P1(−1/2) und P2(2/4) bestimmen.",
    {"P1": ("-1", "2"), "P2": ("2", "4")}, "slope",
    "Folie 5. Schreibweise P(x/y): P1 hat x = −1 und y = 2.")

_ex("SW1.2", "Gerade durch zwei Punkte",
    "Die Gleichung der Geraden durch zwei Punkte mit verschiedenen "
    "x-Koordinaten berechnen.",
    {"P1": ("-1", "2"), "P2": ("2", "4")}, "line_through",
    "Folie 7 lässt die Punkte frei. Hier dieselben wie in SW1.1; "
    "probier auch eigene aus.")

_ex("SW1.3", "Sekante an x² (zwei Stellen)",
    "Sekante zu f(x) = x² mit x1 = −1 und x2 = 3.",
    {"f": "x^2", "x1": "-1", "x2": "3"}, "secant", "Folie 9.")

_ex("SW1.4", "Sekante an x² (Stelle und Abstand)",
    "Sekante zu f(x) = x² mit x0 = 1 und h = 1/2.",
    {"f": "x^2", "x0": "1", "h": "1/2"}, "secant_h", "Folie 10.")

_ex("SW1.5a", "Tangente an x² bei 2 (Grenzwert x → x0)",
    "Tangente zu f(x) = x² an der Stelle x0 = 2 über "
    "lim_{x→x0} (f(x) − f(x0))/(x − x0).",
    {"f": "x^2", "x0": "2", "kwargs": {"variant": "x"}}, "tangent", "Folie 12.")

_ex("SW1.5b", "Tangente an x² bei 2 (Grenzwert h → 0)",
    "Tangente zu f(x) = x² an der Stelle x0 = 2 über "
    "lim_{h→0} (f(x0 + h) − f(x0))/h.",
    {"f": "x^2", "x0": "2", "kwargs": {"variant": "h"}}, "tangent", "Folie 13.")

_ex("SW1.6a", "Ableitungsfunktion von x³",
    "Die Formel für die Ableitung auf p1(x) = x³ anwenden.",
    {"f": "x^3"}, "derivative_by_definition", "Folie 15.")

_ex("SW1.6b", "Ableitungsfunktion von x⁵",
    "Die Formel für die Ableitung auf p5(x) = x⁵ anwenden.",
    {"f": "x^5"}, "derivative_by_definition",
    "Folie 15. Hinweis der Folie: binomischer Satz für (x + h)⁵.")

_ex("SW1.6c", "Ableitungsfunktion von 1/x",
    "Die Formel für die Ableitung auf r(x) = 1/x anwenden.",
    {"f": "1/x"}, "derivative_by_definition", "Folie 15.")

_ex("SW1.6d", "Vermutung für xⁿ",
    "Vermutung, wie die Ableitung von xⁿ lautet — und die Herleitung dazu.",
    {"f": "x^n"}, "derivative_by_definition",
    "Folie 15. Vergleiche mit den Ergebnissen für x³, x⁵ und 1/x = x⁻¹.")

_ex("SW1.7a", "Ableitung von sin x",
    "Wie könnte die Ableitungsfunktion zu t1(x) = sin(x) lauten?",
    {"f": "sin(x)"}, "derivative_by_definition",
    "Folie 15. Die Herleitung braucht zwei Grenzwerte aus SW2.")

_ex("SW1.7b", "Ableitung von cos x",
    "Wie könnte die Ableitungsfunktion zu t2(x) = cos(x) lauten?",
    {"f": "cos(x)"}, "derivative_by_definition", "Folie 15.")

# -- Semesterwoche 2: Grenzwert und Stetigkeit --------------------------------

_ex("SW2.1a", "Wiederholung: Sekante an x³/5",
    "Gleichung der Sekante zu f(x) = x³/5 durch die Punkte an den Stellen "
    "−1 und 2.",
    {"f": "x^3/5", "x1": "-1", "x2": "2"}, "secant", "Folie 5.")

_ex("SW2.1b", "Wiederholung: Tangente an 1/x",
    "Gleichung der Tangente zu g(x) = 1/x an der Stelle x0 = 1.",
    {"f": "1/x", "x0": "1"}, "tangent", "Folie 5.")

_ex("SW2.2", "Grenzwert (x² − 1)/(x − 1)",
    "Grenzwert für x → 1.",
    {"f": "(x^2-1)/(x-1)", "x0": "1"}, "limit",
    "Folie 10. An der Stelle 1 ist die Funktion nicht definiert.")

_ex("SW2.3a", "Abschnittsweise Funktion f: x² und 2 − x",
    "Grenzwert von f für x → 1 mit f(x) = x² für x < 1 und 2 − x für x ≥ 1.",
    {"f": "x^2 if x<1 else 2-x", "x0": "1"}, "limit", "Folie 10.")

_ex("SW2.3b", "Abschnittsweise Funktion g: x² und x − 1",
    "Grenzwert von g für x → 1 mit g(x) = x² für x < 1 und x − 1 für x ≥ 1.",
    {"f": "x^2 if x<1 else x-1", "x0": "1"}, "limit",
    "Folie 10 (dort steht beim Funktionsnamen versehentlich f statt g).")

_ex("SW2.4a", "Grenzwert des Betrags",
    "Grenzwert von |x| für x → 0.",
    {"f": "abs(x)", "x0": "0"}, "limit", "Folie 10.")

_ex("SW2.4b", "Grenzwert der Heaviside-Funktion",
    "Grenzwert von H(x) für x → 0 mit H(x) = 0 für x < 0 und 1 für x ≥ 0.",
    {"f": "0 if x<0 else 1", "x0": "0"}, "limit", "Folie 10.")

_ex("SW2.4c", "Grenzwert der Signum-Funktion",
    "Grenzwert von sgn(x) für x → 0.",
    {"f": "sgn(x)", "x0": "0"}, "limit", "Folie 11.")

_ex("SW2.5a", "1/x² für x → ∞",
    "Verhalten von 1/x² im Unendlichen.",
    {"f": "1/x^2", "kwargs": {"direction": "+"}}, "limit_infinity", "Folie 11.")

_ex("SW2.5b", "1/x² für x → 0 von rechts",
    "Rechtsseitiger Grenzwert von 1/x² an der Stelle 0.",
    {"f": "1/x^2", "x0": "0", "kwargs": {"side": "+"}}, "limit", "Folie 11.")

_ex("SW2.5c", "1/x² für x → 0 von links",
    "Linksseitiger Grenzwert von 1/x² an der Stelle 0.",
    {"f": "1/x^2", "x0": "0", "kwargs": {"side": "-"}}, "limit", "Folie 11.")

_ex("SW2.6", "Grenzwert von sin(1/x)",
    "Grenzwert von sin(1/x) für x → 0.",
    {"f": "sin(1/x)", "x0": "0"}, "limit",
    "Folie 11. Überlege dir zwei Folgen gegen 0 mit verschiedenen Funktionswerten.")

_ex("SW2.7a", "Grenzwert von sin(x)/x",
    "Grenzwert von sin(x)/x für x → 0.",
    {"f": "sin(x)/x", "x0": "0"}, "limit",
    "Folie 11. Einschnürungssatz (Squeezing Theorem).")

_ex("SW2.7b", "Grenzwert von (1 − cos x)/x",
    "Grenzwert von (1 − cos(x))/x für x → 0.",
    {"f": "(1-cos(x))/x", "x0": "0"}, "limit", "Folie 11.")

_ex("SW2.8a", "Ableitung von sin über den Grenzwert",
    "(sin x)' = lim_{h→0} (sin(x + h) − sin(x))/h berechnen.",
    {"f": "sin(x)"}, "derivative_by_definition",
    "Folie 11. Additionstheorem und die beiden Grenzwerte aus SW2.7.")

_ex("SW2.8b", "Ableitung von cos über den Grenzwert",
    "(cos x)' über den Grenzwert berechnen.",
    {"f": "cos(x)"}, "derivative_by_definition", "Folie 11.")

_ex("SW2.9a", "tan x für x → π/2 von rechts",
    "Uneigentlicher Grenzwert von tan(x) für x → π/2 von rechts.",
    {"f": "tan(x)", "x0": "pi/2", "kwargs": {"side": "+"}}, "limit",
    "Folie 8. Die Folie ordnet die Vorzeichen anders zu — rechne selbst nach: "
    "rechts von π/2 ist tan negativ.")

_ex("SW2.9b", "tan x für x → π/2 von links",
    "Uneigentlicher Grenzwert von tan(x) für x → π/2 von links.",
    {"f": "tan(x)", "x0": "pi/2", "kwargs": {"side": "-"}}, "limit", "Folie 8.")

for _suffix, _title, _f, _x0 in [
        ("a", "(x² − 1)/(x − 1)", "(x^2-1)/(x-1)", "1"),
        ("b", "f mit x² und 2 − x", "x^2 if x<1 else 2-x", "1"),
        ("c", "g mit x² und x − 1", "x^2 if x<1 else x-1", "1"),
        ("d", "|x|", "abs(x)", "0"),
        ("e", "Heaviside H(x)", "0 if x<0 else 1", "0"),
        ("f", "sgn(x)", "sgn(x)", "0"),
        ("g", "1/x²", "1/x^2", "0"),
        ("h", "sin(1/x)", "sin(1/x)", "0"),
        ("i", "sin(x)/x", "sin(x)/x", "0"),
        ("j", "(1 − cos x)/x", "(1-cos(x))/x", "0")]:
    _ex(f"SW2.10{_suffix}", f"Stetigkeit von {_title}",
        f"Ist die Funktion an der Stelle {_x0} stetig? Links- und rechtsseitiger "
        "Grenzwert mit dem Funktionswert vergleichen.",
        {"f": _f, "x0": _x0}, "continuity", "Folie 16.")

_ex("SW2.11", "Stetigkeit von sgn²",
    "Ist die Funktion sgn²(x) = (sgn(x))² an der Stelle 0 stetig?",
    {"f": "sgn(x)^2", "x0": "0"}, "continuity",
    "Folie 16. Achtung: sgn(0) = 0, also ist auch sgn²(0) = 0.")

# -- Semesterwoche 3: Ableitungsregeln -----------------------------------------

_ex("SW3.1", "Polynom ableiten",
    "f(x) = 3x² − 5x + 7 mit Summen-, Faktor- und Summandenregel ableiten.",
    {"f": "3x^2 - 5x + 7"}, "diff", "Folie 9.")

_ex("SW3.2", "Produktregel: x·eˣ",
    "f(x) = x·eˣ ableiten.",
    {"f": "x", "g": "e^x"}, "diff_product", "Folie 12.")

_ex("SW3.3a", "Produktregel mit drei Faktoren (allgemein)",
    "(f·g·h)' allgemein herleiten, indem man zuerst f·g als einen Faktor "
    "auffasst.",
    {"f": "f(x)", "g": "g(x)", "h": "h(x)"}, "triple_product", "Folie 13.")

_ex("SW3.3b", "Produktregel mit drei Faktoren: x·sin x·eˣ",
    "f(x) = x·sin(x)·eˣ ableiten.",
    {"f": "x*sin(x)*e^x"}, "diff",
    "Folie 13 (konkretes Beispiel, hier selbst gewählt). "
    "Auch hier wandert die Ableitung von Faktor zu Faktor.")

_ex("SW3.4", "Quotientenregel: x/eˣ",
    "f(x) = x/eˣ ableiten.",
    {"f": "x", "g": "e^x"}, "diff_quotient", "Folie 16.")

_ex("SW3.5", "Kettenregel: ln(x² + 1)",
    "f(x) = ln(x² + 1) mit äusserer Funktion g(y) = ln y und innerer "
    "Funktion h(x) = x² + 1 ableiten.",
    {"outer": "ln(x)", "inner": "x^2+1"}, "diff_chain", "Folie 19.")

_ex("SW3.6a", "Umkehrfunktion: ln x",
    "Die Ableitung von f(x) = ln x aus der Umkehrfunktion g(x) = eˣ "
    "herleiten.",
    {"f": "ln(x)"}, "diff_inverse", "Folie 22.")

_ex("SW3.6b", "Umkehrfunktion: √x",
    "Die Ableitung von f(x) = √x aus der Umkehrfunktion g(x) = x² "
    "herleiten.",
    {"f": "sqrt(x)"}, "diff_inverse",
    "Folie 23. Zur Kontrolle auch als x^(1/2) mit der Potenzregel.")

_ex("SW3.7", "Regeltabelle",
    "Alle Ableitungsregeln in Newton- und Leibniz-Schreibweise.",
    {}, "rule_table", "Folie 24.")

# -- Semesterwoche 4: Monotonie und Extrema ----------------------------------

_SW4_F = "x^5 - 7x^4 + 10x^3 + 18x^2 - 27x - 27"

_ex("SW4.1", "Beispielfunktion: Ableitungen",
    "f' und f'' der Beispielfunktion bilden.",
    {"f": _SW4_F, "kwargs": {"n": 2}}, "diff", "Folie 5.")

_ex("SW4.2", "Erste Ableitung und Monotonie",
    "Wo wächst bzw. fällt f? Vorzeichentabelle von f'.",
    {"f": _SW4_F}, "monotony", "Folie 7.")

_ex("SW4.3", "Kritische Punkte",
    "Die kritischen Stellen (f'(x0) = 0) und Punkte bestimmen und einordnen.",
    {"f": _SW4_F}, "critical_points", "Folie 9.")

_ex("SW4.4", "Zweite Ableitung und Krümmung",
    "Wo ist f linksgekrümmt, wo rechtsgekrümmt?",
    {"f": _SW4_F}, "curvature", "Folie 11.")

_ex("SW4.5", "Lokale Extrema",
    "Welche kritischen Punkte sind relative Minima oder Maxima, welche "
    "Sattelpunkte?",
    {"f": _SW4_F}, "extrema",
    "Folie 13. Bei f'(x0) = 0 und f''(x0) = 0 sagt das Kriterium nichts aus.")

_ex("SW4.6", "Ganze Kurvendiskussion",
    "Monotonie, kritische Punkte, Krümmung und Extrema der Beispielfunktion "
    "zusammen.",
    {"f": _SW4_F}, "curve_discussion", "Folien 5 bis 13.")

# -- Semesterwoche 5: Numerische Mathematik I ------------------------------------

_ex("SW5.1", "Bisektion für x² − 1.5",
    "Eine Nullstelle von f(x) = x² − 1.5 im Intervall [1, 4] durch Halbieren "
    "des Intervalls bis zur Länge 10⁻⁶ bestimmen.",
    {"f": "x^2 - 1.5", "a": "1", "b": "4", "kwargs": {"tol": 1e-6}}, "bisection",
    "Folie 6. Funktion und Intervall wie im Notebook newton.ipynb (l = 1, r = 4).")

_ex("SW5.2", "Newton-Verfahren für x² − 1.5",
    "Eine Nullstelle von f(x) = x² − 1.5 mit dem Newton-Verfahren und "
    "Startwert x0 = 3 bestimmen.",
    {"f": "x^2 - 1.5", "x0": "3"}, "newton",
    "Folie 9; Notebook newton.ipynb (Startwert 3, f'(x) = 2x).")

_ex("SW5.3", "Zentrale Differenz für x³ − 5",
    "f'(1) für f(x) = x³ − 5 mit der zentralen Differenz und h = 10⁻⁶ "
    "näherungsweise berechnen.",
    {"f": "x^3 - 5", "x0": "1", "kwargs": {"h": 1e-6, "kind": "zentral"}}, "numeric_diff",
    "Folie 11; Notebook Ableitungsfunktion.ipynb.")

_ex("SW5.4", "Newton-Verfahren mit numerischer Ableitung",
    "Die Nullstelle von f(x) = x³ − 5 mit dem Newton-Verfahren (Startwert 3) "
    "bestimmen, f' dabei zentral numerisch genähert.",
    {"f": "x^3 - 5", "x0": "3", "kwargs": {"numerisch": True}}, "newton",
    "Notebook Ableitungsfunktion.ipynb (dort mit festem h = 1e-9; hier mit der "
    "optimalen Schrittweite ∛ε·max(1,|x|)).")

_ex("SW5.5", "Fehler und Schrittweite (eigenes Beispiel)",
    "Den Fehler der Vorwärtsdifferenz für f(x) = eˣ bei x0 = 1 für "
    "h = 10⁻¹ … 10⁻¹⁶ bestimmen und die beste Schrittweite ablesen.",
    {"f": "exp(x)", "x0": "1", "kwargs": {"kind": "vorwaerts"}}, "diff_error_table",
    "Eigenes Beispiel zu Folie 11 (Fehlerordnung h, optimale Schrittweite √ε_Mach ≈ 1.5e−8).")

# -- Semesterwoche 6: Höhere Ableitungen und Taylor -----------------------------

_ex("SW6.1", "MacLaurin-Polynom von eˣ (eigenes Beispiel)",
    "Das MacLaurin-Polynom 4. Grades von f(x) = eˣ aufstellen.",
    {"f": "exp(x)", "n": 4}, "maclaurin",
    "Eigenes Beispiel zur Herleitung auf Folie 7/8: aₖ = f⁽ᵏ⁾(0)/k!.")

_ex("SW6.2", "MacLaurin-Polynom von sin x (eigenes Beispiel)",
    "Das MacLaurin-Polynom 5. Grades von f(x) = sin(x) aufstellen.",
    {"f": "sin(x)", "n": 5}, "maclaurin", "Eigenes Beispiel zu Folie 8.")

_ex("SW6.3", "Taylor-Polynom von ln x um x₀ = 1 (eigenes Beispiel)",
    "Das Taylor-Polynom 3. Grades von f(x) = ln(x) um x₀ = 1 aufstellen.",
    {"f": "ln(x)", "x0": "1", "n": 3}, "taylor",
    "Eigenes Beispiel zu Folie 8. Um x₀ = 0 gibt es keine Entwicklung, ln ist dort nicht definiert.")

_ex("SW6.4", "Sonderfall: x⁴ an der Stelle 0 (eigenes Beispiel)",
    "Art des kritischen Punkts von f(x) = x⁴ bei x₀ = 0 bestimmen, obwohl f''(0) = 0 ist.",
    {"f": "x^4", "x0": "0"}, "higher_order_test",
    "Folie 5, Sonderfälle: erste nichtverschwindende Ableitung f⁽⁴⁾(0) = 24 > 0, k gerade ⇒ Minimum.")

_ex("SW6.5", "Sonderfall: x³ an der Stelle 0 (eigenes Beispiel)",
    "Art des kritischen Punkts von f(x) = x³ bei x₀ = 0 bestimmen.",
    {"f": "x^3", "x0": "0"}, "higher_order_test",
    "Folie 5: erste nichtverschwindende Ableitung f‴(0) = 6, k ungerade ⇒ Wendepunkt "
    "mit waagerechter Tangente (Sattelpunkt).")

_ex("SW6.6", "Funktionsüberblick zu x²/(x − 1) (eigenes Beispiel)",
    "Definitions- und Wertebereich, Symmetrie, Nullstellen, Pole und Asymptoten "
    "von f(x) = x²/(x − 1) bestimmen.",
    {"f": "x^2/(x-1)"}, "curve_basics",
    "Folie 3 (Lernziele der Kurvendiskussion). Ableitungen, Extrema und Wendepunkte "
    "dazu: SW4.6 bzw. curve_discussion.")

# -- Semesterwoche 7: Optimierung ----------------------------------------------

_ex("SW7.1", "Kurvendiskussion: Nullstellen, Extrema, Wende- und Sattelpunkte",
    "Für f(x) = −x⁴/6 + 2x³/3 + 2 die Nullstellen, Extrema sowie Wende- und Sattelpunkte "
    "bestimmen.",
    {"f": "-1/6*x^4 + 2/3*x^3 + 2"}, "curve_sketch",
    "Folie 5 und Notizen im Unterricht. Reihenfolge wie dort: Nullstellen (−1.3 und 4.2), "
    "kritische Punkte f'(x) = 0 (x = 0 und x = 3), Prüfung mit f'' und f''': Sattelpunkt bei 0, "
    "Maximum bei 3, Wendepunkt bei 2.")

_ex("SW7.2", "MacLaurin-Polynom von e^(2x)",
    "Die Funktion f(x) = e^(2x) an der Stelle x₀ = 0 in ein MacLaurin-Polynom entwickeln.",
    {"f": "exp(2*x)", "n": 3}, "maclaurin",
    "Folie 6 und Notizen: T(x) = 1 + 2x + 2x² + 4/3·x³ + …")

_ex("SW7.3", "Taylor-Polynom von 1/x um x₀ = 1",
    "Die Funktion f(x) = 1/x an der Stelle x₀ = 1 in ein Taylor-Polynom entwickeln.",
    {"f": "1/x", "x0": "1", "n": 3}, "taylor",
    "Folie 6 und Notizen: aₖ = (−1)ᵏ, also T(x) = Σ (−1)ᵏ (x − 1)ᵏ.")

_ex("SW7.4", "Optimierung: Zylinder mit grösstem Volumen in einer Kugel",
    "Einen Zylinder mit maximalem Volumen in eine Kugel mit Radius R einbeschreiben.",
    {"target": "r^2*pi*h", "constraint": "R^2 = r^2 + (h/2)^2",
     "kwargs": {"eliminate": "r^2", "var": "h", "domain": (0, "2R")}}, "optimize",
    "Folie 8 und Notizen: V = r²πh; Nebenbedingung R² = r² + (h/2)²; V(h) = R²πh − h³π/4; "
    "h = 2R/√3, V'' < 0 ⇒ Maximum. Der Bereich 0 < h < 2R verwirft das negative h.")

_ex("SW7.5", "Optimierung: Holzstück mit maximaler rechteckiger Grundfläche",
    "Ein Holzstück (a = 4, b = 5) hat eine abgebrochene Ecke, die Bruchkante ist "
    "H(x) = 4 + 2x − x². Welches Rechteck A(x) = (4 − x)·H(x) hat maximalen Flächeninhalt?",
    {"target": "(4-x)*(4+2*x-x^2)", "constraint": None, "kwargs": {"var": "x"}}, "optimize",
    "Folien 9 und 10. Zielfunktion x³ − 6x² + 4x + 16, kritische Stellen 2 ∓ (2/3)√6. "
    "Auf der Folie steht x₂ und B(x₁) als 3.3630, richtig ist 3.6330 (Zahlendreher). "
    "Die Folie rechnet ohne Bereich; mit domain=(0, 1) (Bruchkante) bleibt nur x₁.")

_ex("SW7.6", "Optimierung: Zaun an einer Wand",
    "Mit einem Zaun der Länge L soll an einer geraden Wand ein rechteckiges Stück Land "
    "eingezäunt werden, so dass der Flächeninhalt maximal wird. Seitenlängen und Fläche bestimmen.",
    {"target": "L1*L2", "constraint": "L = 2*L1 + L2",
     "kwargs": {"eliminate": "L1", "var": "L2", "domain": (0, "L")}}, "optimize",
    "Notizen im Unterricht: L = 2L₁ + L₂, F = L₁L₂; L₂ = L/2, L₁ = L/4, F'' = −1 < 0 ⇒ Maximum.")

# -- Semesterwoche 8: Bestimmtes Integral ---------------------------------------

_ex("SW8.1", "Rechtecksummen für ∫ x² dx von 1 bis 2",
    "Ober- und Untersumme für ∫₁² x² dx mit n = 4, 10, 100, 1000 Rechtecken berechnen.",
    {"f": "x^2", "a": "1", "b": "2", "n": [4, 10, 100, 1000]}, "rectangle_sums",
    "Folie 7 (Python-Notebook integration-rechtecke.ipynb). Die Werte von n sind frei gewählt "
    "(TODO: das Notebook liegt nicht vor).")

_ex("SW8.2", "Grenzwert der Obersumme für ∫ x² dx von 1 bis 2",
    "Den Flächeninhalt ∫₁² x² dx als Grenzwert der Obersumme berechnen.",
    {"f": "x^2", "a": "1", "b": "2"}, "integral_by_limit",
    "Folie 8: Δx = 1/n, xₖ = (n + k)/n, Ō = 7/3 + 3/(2n) + 1/(6n²), Grenzwert 7/3.")

_ex("SW8.3", "Faulhabersche Formeln",
    "Die Summen 1ᵖ + 2ᵖ + … + nᵖ für p = 0, 1, 2, 3 als Polynome in n angeben.",
    {"p": 3}, "faulhaber",
    "Folie 10: n; n²/2 + n/2; n³/3 + n²/2 + n/6; n⁴/4 + n³/2 + n²/4.")

_ex("SW8.4", "Hauptsatz (Ausblick): ∫ x² dx von 1 bis 2",
    "Das Integral ∫₁² x² dx mit der Stammfunktion berechnen.",
    {"f": "x^2", "a": "1", "b": "2"}, "definite_integral",
    "Folie 11 (Ausblick): [x³/3] von 1 bis 2 = 8/3 − 1/3 = 7/3.")

_ex("SW8.5", "Rechtecksummen für 1/x auf [1/2, 2] (eigenes Beispiel)",
    "Ober- und Untersumme für ∫ 1/x dx von 1/2 bis 2 mit n = 5 Rechtecken berechnen.",
    {"f": "1/x", "a": "1/2", "b": "2", "n": 5}, "rectangle_sums",
    "Eigenes Beispiel zur Zeichnung auf Folie 5 (fallende Funktion: die Obersumme nimmt die "
    "linken Randwerte). Funktion und Grenzen sind nach der Zeichnung gewählt, nicht auf der Folie angegeben.")

# -- Semesterwoche 9: Unbestimmtes Integral und Hauptsatz ------------------------

_ex("SW9.1", "Eigenschaften bestimmter Integrale an x² (eigenes Beispiel)",
    "Additivität, Vorzeichen, gleiche und vertauschte Grenzen für f(x) = x² mit a = 0, b = 3, c = 1 nachrechnen.",
    {"f": "x^2", "a": "0", "b": "3", "kwargs": {"c": "1"}}, "integral_properties",
    "Folie 5. ∫₀³ x² = 9, ∫₀¹ = 1/3, ∫₃¹ = 1/3 − 9; vertauscht −9.")

_ex("SW9.2", "Vorzeichenwechsel: sin x auf [0, 2π] (eigenes Beispiel)",
    "Die Eigenschaften von Folie 5 für f(x) = sin(x) auf [0, 2π] prüfen und erklären, warum das Integral 0 ist.",
    {"f": "sin(x)", "a": "0", "b": "2*pi"}, "integral_properties",
    "Folie 5: die Vorzeichenregel gilt nur ohne Vorzeichenwechsel; positive und negative Fläche heben sich auf.")

_ex("SW9.3", "Flächenfunktion von 2x mit zwei unteren Grenzen (eigenes Beispiel)",
    "Fₐ(x) = ∫ₐˣ 2t dt für a₁ = 0 und a₂ = 1 bestimmen und die Differenz F₁ − F₂ berechnen.",
    {"f": "2x", "a": "0", "kwargs": {"a2": "1"}}, "area_function",
    "Folie 7 und 8: F₁ = x², F₂ = x² − 1, F₁ − F₂ = 1 = ∫₀¹ 2t dt, eine Konstante.")

_ex("SW9.4", "Stammfunktion von x² (eigenes Beispiel)",
    "Eine Stammfunktion von f(x) = x² angeben, die Probe F' = f machen und das unbestimmte Integral aufschreiben.",
    {"f": "x^2"}, "antiderivative",
    "Folie 3 und 7: Stammfunktion, Flächenfunktion und unbestimmtes Integral sind synonym; ∫ x² dx = x³/3 + C.")

_ex("SW9.5", "Hauptsatz: ∫ (x³ − 2x) dx von 0 bis 2 (eigenes Beispiel)",
    "Das Integral ∫₀² (x³ − 2x) dx mit der Stammfunktion berechnen und deuten.",
    {"f": "x^3-2x", "a": "0", "b": "2"}, "fundamental_theorem",
    "Folie 11: F = x⁴/4 − x², F(2) − F(0) = 0 − 0 = 0; Fläche über und unter der x-Achse gleich gross.")

_ex("SW9.6", "Hauptsatz: ∫ sin x dx von 0 bis π (eigenes Beispiel)",
    "Das Integral ∫₀^π sin(x) dx mit der Stammfunktion berechnen.",
    {"f": "sin(x)", "a": "0", "b": "pi"}, "fundamental_theorem",
    "Folie 11: F = −cos x, F(π) − F(0) = 1 − (−1) = 2.")

# -- Semesterwoche 10: Substitution --------------------------------------------

_ex("SW10.1", "Einführung: ∫ x cos(x²) dx",
    "Das unbestimmte Integral mit u = x² lösen.",
    {"f": "x cos(x^2)", "u": "x^2"}, "substitution",
    "Folie 5: u' = 2x, x dx = ½ du, Ergebnis ½ sin(x²) + C.")

_ex("SW10.2a", "Bestimmtes Integral: ∫₀¹ x √(1 + x²) dx",
    "Mit u = 1 + x² lösen und die Grenzen mitsubstituieren.",
    {"f": "x sqrt(1+x^2)", "u": "1+x^2", "kwargs": {"a": "0", "b": "1"}}, "substitution",
    "Folie 6: u(0) = 1, u(1) = 2, Ergebnis (√8 − 1)/3.")

_ex("SW10.2b", "Unbestimmtes Integral: ∫ x √(1 + x²) dx",
    "Mit u = 1 + x² lösen und rücksubstituieren.",
    {"f": "x sqrt(1+x^2)", "u": "1+x^2"}, "substitution",
    "Folie 7: ⅓ √(1 + x²)³ + C.")

_ex("SW10.3", "∫ (2x − 3)⁶ dx",
    "Mit u = 2x − 3 lösen.",
    {"f": "(2x-3)^6", "u": "2x-3"}, "substitution",
    "Folie 8: dx = ½ du, Ergebnis (2x − 3)⁷/14 + C.")

_ex("SW10.4", "∫ eˣ/(eˣ + 5) dx",
    "Mit u = eˣ + 5 lösen.",
    {"f": "e^x/(e^x+5)", "u": "e^x+5"}, "substitution",
    "Folie 9: eˣ dx = du, ∫ 1/u du = ln|u| + C = ln(eˣ + 5) + C.")

_ex("SW10.5", "Viertelkreis: ∫₀¹ √(1 − x²) dx",
    "Mit x = sin t lösen (t(0) = 0, t(1) = π/2) und den Wert deuten.",
    {"f": "sqrt(1-x^2)", "x_of_t": "sin(t)", "a": "0", "b": "1", "t_limits": ("0", "pi/2")},
    "substitution_inverse",
    "Folie 10: 2 cos² t = 1 + (sin t cos t)', Ergebnis π/4 (Viertel der Kreisfläche).")

_ex("SW10.6", "Notizen: ∫₀² x (x² + 1)³ dx",
    "Mit u = x² + 1 lösen; u(0) = 1, u(2) = 5.",
    {"f": "x(x^2+1)^3", "u": "x^2+1", "kwargs": {"a": "0", "b": "2"}}, "substitution",
    "Notizen aus dem Unterricht: [u⁴/8] von 1 bis 5 = 625/8 − 1/8 = 78.")

_ex("SW10.7", "Notizen: ∫ sin(2x + 3) dx",
    "Mit u = 2x + 3 lösen.",
    {"f": "sin(2x+3)", "u": "2x+3"}, "substitution",
    "Notizen: du = 2 dx, Ergebnis −½ cos(2x + 3) + C.")

_ex("SW10.8", "Notizen: ∫₀^{π/8} sin⁵(2x) cos(2x) dx",
    "Mit u = sin(2x) lösen und die Grenzen mitsubstituieren.",
    {"f": "sin(2x)^5 cos(2x)", "u": "sin(2x)", "kwargs": {"a": "0", "b": "pi/8"}}, "substitution",
    "Notizen: du = 2 cos(2x) dx, [u⁶/12] von 0 bis √2/2 = 1/96.")

_ex("SW10.9", "Notizen: ∫₀^{π/3} cos x/(1 + 4 sin² x) dx",
    "Mit u = sin x lösen; beide Wege zeigen (Grenzen substituieren oder rücksubstituieren).",
    {"f": "cos(x)/(1+4sin(x)^2)", "u": "sin(x)", "kwargs": {"a": "0", "b": "pi/3"}}, "substitution",
    "Notizen: Integrationstafel ∫ 1/(1 + 4u²) du = ½ arctan(2u); u(π/3) = √3/2; Ergebnis π/6.")


# -- Semesterwoche 11: Partielle Integration, uneigentliche Integrale ----------

_ex("SW11.1", "Partielle Integration: ∫ x eˣ dx",
    "Mit u = x und v' = eˣ lösen und die Probe durch Ableiten machen.",
    {"f": "x e^x"}, "by_parts",
    "Folie 6: (x − 1) eˣ + C.")

_ex("SW11.2", "Mehrfache Anwendung: ∫ x² cos x dx",
    "Zweimal partiell integrieren (u₁ = x², u₂ = 2x).",
    {"f": "x^2 cos(x)"}, "by_parts",
    "Folie 7: (x² − 2) sin x + 2x cos x + C.")

_ex("SW11.3", "Sackgasse mit Ausweg: ∫ cos²(x) dx",
    "Partiell integrieren, mit sin² + cos² = 1 auf I zurückführen und nach I auflösen.",
    {"f": "cos(x)^2"}, "by_parts_cycle",
    "Folie 8: I = ½ (x + sin x cos x) + C.")

_ex("SW11.4", "Rechentrick: ∫ ln x dx",
    "ln(x) als ln(x)·1 schreiben und partiell integrieren.",
    {"f": "ln(x)"}, "by_parts",
    "Folie 9: x ln x − x + C = x (ln x − 1) + C.")

_ex("SW11.5", "Bestimmtes Integral: ∫₁⁵ ln x dx",
    "Wie SW11.4, mit den Grenzen 1 und 5.",
    {"f": "ln(x)", "kwargs": {"a": "1", "b": "5"}}, "by_parts",
    "Folie 10: 5 ln 5 − 4.")

_ex("SW11.6", "Rekursionsformel: Iₙ = ∫ xⁿ eˣ dx",
    "Iₙ = xⁿ eˣ − n·Iₙ₋₁ herleiten und I₁ bis I₃ ausrechnen.",
    {"n": 3}, "parts_recursion",
    "Folie 11: I₃ = (x³ − 3x² + 6x − 6) eˣ + C.")

_ex("SW11.7", "Uneigentliches Integral, konvergent: ∫₁^∞ 1/x³ dx",
    "Obere Grenze durch b ersetzen und b → ∞.",
    {"f": "1/x^3", "a": "1", "b": "oo"}, "improper_integral",
    "Folie 14: I_b = ½ (1 − 1/b²) → 1/2.")

_ex("SW11.8", "Uneigentliches Integral, divergent: ∫₁^∞ 1/x dx",
    "Obere Grenze durch b ersetzen und b → ∞.",
    {"f": "1/x", "a": "1", "b": "oo"}, "improper_integral",
    "Folie 15: I_b = ln b → ∞, das Integral divergiert.")

_ex("SW11.9", "Polstelle an der Grenze: ∫₀¹ 1/√(1 − x) dx",
    "Obere Grenze durch t ersetzen, t → 1⁻.",
    {"f": "1/sqrt(1-x)", "a": "0", "b": "1"}, "improper_integral",
    "Folie 16: I_t = 2 (1 − √(1 − t)) → 2; auch in den Notizen.")

_ex("SW11.10", "Fläche zwischen f(x) = x³ − 4x und g(x) = x² + 2x",
    "Schnittpunkte bestimmen und die eingeschlossene Fläche berechnen («oben minus unten»).",
    {"f": "x^3-4x", "g": "x^2+2x"}, "area_between",
    "Folie 18: Schnittpunkte −2, 0, 3; A = 16/3 + 63/4 = 253/12.")

_ex("SW11.11", "Notizen: ∫ von −∞ bis 1 von x² eˣ dx",
    "Zweimal partiell integrieren, dann a → −∞ (Stammfunktion (x² − 2x + 2) eˣ).",
    {"f": "x^2 e^x", "a": "-oo", "b": "1"}, "improper_integral",
    "Notizen aus dem Unterricht: (1 − 2 + 2)·e − 0 = e.")


# -- Semesterwoche 12: Anwendungen der Integralrechnung -----------------------
# Die Folien listen nur die Themen mit Papula-Seiten und rechnen nichts vor: alles eigene Beispiele.

_ex("SW12.1", "Flächeninhalt gegen orientierten Flächeninhalt: sin x auf [0, 2π] (eigenes Beispiel)",
    "Die Fläche zwischen dem Graphen von sin(x) und der x-Achse auf [0, 2π] und das orientierte Integral berechnen.",
    {"f": "sin(x)", "g": "0", "kwargs": {"a": "0", "b": "2*pi"}}, "area_between",
    "Flächeninhalt 4, orientiert 0: positive und negative Fläche heben sich im Integral auf.")

_ex("SW12.2", "Fläche zwischen zwei Graphen: x und x² (eigenes Beispiel)",
    "Die von f(x) = x und g(x) = x² eingeschlossene Fläche berechnen.",
    {"f": "x", "g": "x^2"}, "area_between",
    "Schnittpunkte 0 und 1, A = ∫₀¹ (x − x²) dx = 1/6.")

_ex("SW12.3", "Kegel als Rotationskörper um die x-Achse (eigenes Beispiel)",
    "Das Volumen bei Rotation von f(x) = x auf [0, 1] um die x-Achse berechnen.",
    {"f": "x", "a": "0", "b": "1"}, "rotation_volume",
    "V = π ∫₀¹ x² dx = π/3, Kontrolle mit der Kegelformel πr²h/3 mit r = h = 1.")

_ex("SW12.4", "Kugel: Rotation des Halbkreises um die x-Achse (eigenes Beispiel)",
    "Das Volumen bei Rotation von f(x) = √(1 − x²) auf [−1, 1] um die x-Achse berechnen.",
    {"f": "sqrt(1-x^2)", "a": "-1", "b": "1"}, "rotation_volume",
    "V = π ∫ (1 − x²) dx = 4π/3, das Kugelvolumen für r = 1.")

_ex("SW12.5", "Paraboloid: Rotation von y = x² um die y-Achse (eigenes Beispiel)",
    "Das Volumen bei Rotation von y = x² mit 0 ≤ x ≤ 2 um die y-Achse berechnen.",
    {"f": "x^2", "a": "0", "b": "2", "kwargs": {"axis": "y"}}, "rotation_volume",
    "V = π ∫ x² dy = π ∫₀⁴ y dy = 8π (Papula-Form mit dy = 2x dx).")

_ex("SW12.6", "Bogenlänge der Neilschen Parabel (eigenes Beispiel)",
    "Die Bogenlänge von f(x) = (2/3) x^(3/2) auf [0, 3] berechnen.",
    {"f": "2/3 x^(3/2)", "a": "0", "b": "3"}, "arc_length",
    "√(1 + f'²) = √(1 + x), s = [(2/3)(1 + x)^(3/2)] von 0 bis 3 = 14/3.")

_ex("SW12.7", "Bogenlänge ohne Stammfunktion: sin x auf [0, π] (eigenes Beispiel)",
    "Die Bogenlänge von f(x) = sin(x) auf [0, π] bestimmen.",
    {"f": "sin(x)", "a": "0", "b": "pi"}, "arc_length",
    "√(1 + cos² x) hat keine elementare Stammfunktion; numerisch s ≈ 3.8202.")

_ex("SW12.8", "Kegelmantel (eigenes Beispiel)",
    "Die Mantelfläche bei Rotation von f(x) = x auf [0, 1] um die x-Achse berechnen.",
    {"f": "x", "a": "0", "b": "1"}, "surface_area",
    "M = 2π ∫ x √2 dx = π√2, Kontrolle mit πrs und s = √2.")

_ex("SW12.9", "Kugeloberfläche (eigenes Beispiel)",
    "Die Mantelfläche bei Rotation von f(x) = √(1 − x²) auf [−1, 1] um die x-Achse berechnen.",
    {"f": "sqrt(1-x^2)", "a": "-1", "b": "1"}, "surface_area",
    "f·√(1 + f'²) = 1, also M = 2π·2 = 4π.")

_ex("SW12.10", "Mantelfläche des Paraboloids um die y-Achse (eigenes Beispiel)",
    "Die Mantelfläche bei Rotation von y = x² mit 0 ≤ x ≤ 1 um die y-Achse berechnen.",
    {"f": "x^2", "a": "0", "b": "1", "kwargs": {"axis": "y"}}, "surface_area",
    "M = 2π ∫ x √(1 + 4x²) dx = π (5√5 − 1)/6.")


# -- Semesterwoche 13: Numerische Integration ----------------------------------

_ex("SW13.1", "Notizen: Trapezregel für (1 − e⁻ˣ)/x auf [1, 2]",
    "∫₁² (1 − e⁻ˣ)/x dx mit der Trapezregel und n = 10 Streifen näherungsweise berechnen.",
    {"f": "(1-exp(-x))/x", "a": "1", "b": "2", "kwargs": {"n": 10, "rule": "trapez"}}, "quadrature",
    "h = 0.1, Σ₁ = y₀ + y₁₀ ≈ 1.064, Σ₂ ≈ 4.695, A ≈ h (½ Σ₁ + Σ₂) ≈ 0.52.")

_ex("SW13.2", "Notizen: Simpson-Regel für (1 − e⁻ˣ)/x auf [1, 2]",
    "Dasselbe Integral mit der Simpson-Regel und 4 Doppelstreifen (n = 8 Streifen) berechnen.",
    {"f": "(1-exp(-x))/x", "a": "1", "b": "2", "kwargs": {"n": 8, "rule": "simpson"}}, "quadrature",
    "h = 1/8, Σ₁ ≈ 1.064, Σ₂ ≈ 2.088, Σ₃ ≈ 1.56, A ≈ h/3 (Σ₁ + 4Σ₂ + 2Σ₃) ≈ 0.522.")

_ex("SW13.3", "Notizen: Bogenlänge von cos x auf [0, π/2] mit Simpson",
    "s = ∫₀^{π/2} √(1 + sin²x) dx mit der Simpson-Regel und 5 Doppelstreifen (n = 10) bestimmen.",
    {"f": "sqrt(1+sin(x)^2)", "a": "0", "b": "pi/2", "kwargs": {"n": 10, "rule": "simpson"}}, "quadrature",
    "h = π/20, Σ₁ ≈ 2.41, Σ₂ ≈ 6.09, Σ₃ ≈ 4.88, s ≈ 1.91 (Notizen mit gerundeten Werten: 1.908).")

_ex("SW13.4", "Rechteckregel für (1 − e⁻ˣ)/x auf [1, 2] (eigenes Beispiel)",
    "Dasselbe Integral mit der Rechteckregel (Höhe am rechten Rand) und n = 10 berechnen.",
    {"f": "(1-exp(-x))/x", "a": "1", "b": "2", "kwargs": {"n": 10, "rule": "rechteck"}}, "quadrature",
    "A ≈ h (y₁ + … + y₁₀) ≈ 0.5128; f fällt, also liegt die Rechteckregel unter dem Wert 0.5227.")

_ex("SW13.5", "Simpson ist exakt für Parabeln (eigenes Beispiel)",
    "∫₀¹ x² dx mit der Simpson-Regel und n = 2 berechnen.",
    {"f": "x^2", "a": "0", "b": "1", "kwargs": {"n": 2, "rule": "simpson"}}, "quadrature",
    "h = 1/2, A = (1/6)(0 + 4·¼ + 1) = 1/3, genau der exakte Wert.")

_ex("SW13.6", "Monte Carlo für √x auf [0, 1] (eigenes Beispiel)",
    "∫₀¹ √x dx mit 10000 Zufallspunkten schätzen.",
    {"f": "sqrt(x)", "a": "0", "b": "1", "kwargs": {"N": 10000}}, "monte_carlo",
    "Trefferanteil mal Rechteckfläche ≈ 2/3; der Fehler fällt nur wie 1/√N.")


# -- Do It Yourself: Verweise ohne Lösung --------------------------------------

def _diy(key, theorie, uebungen):
    _add(Reading(
        key, key.split(".")[0], "Do It Yourself (Literatur und Übungen)",
        "Verweise aus den Folien. Die Aufgaben stehen im Buch und sind hier "
        "nicht abgedruckt, es gibt dazu keine Lösung im Paket.",
        {"Theorie": theorie, "Übungen": uebungen}))


_diy("SW1.DIY", [
    "Video: Differenzen- und Differentialquotient",
    "Wiki: Differenzenquotient",
    "Video: Sekante",
    "Papula Band 1, IV.1.1 und IV.1.2 (Seiten 335 – 340 1/3)",
    "Hughes-Hallet: Zusammenfassung „The Derivative“ (Seite 1127, bis vor der blauen Box)",
    "Hughes-Hallet: Chapter 2.1 (Seiten 76 – 80)",
    "Hughes-Hallet: Chapter 2.2 (Seiten 83 – 87)",
], [
    "Papula Band 1, IV, zu Abschnitt 1: Aufgaben 1a) und b), Seite 426 (Lösung: Seite 778)",
    "Hughes-Hallet, Exercises and Problems for Section 2.1: 2, 4, 11 – 13, 18 – 19 "
    "(Seiten 80 – 81, Lösungen Seite 1146)",
    "Hughes-Hallet, Exercises and Problems for Section 2.2: 1, 6, 10 – 12 "
    "(Seiten 87 – 88, Lösungen Seite 1147)",
])

_diy("SW2.DIY", [
    "Papula Band 1, III.4.1 – 4.4 (Seiten 173 – 189)",
    "Papula Band 1, IV.1.3 (Seiten 340 – 342)",
    "Papula Band 1, IV.2.1 – IV.2.7 (Seiten 343 – 344)",
], [
    "Papula Band 1, III, zu Abschnitt 4: Aufgaben 4, 7, 8 und 9 (Seiten 324 – 325, "
    "Lösungen Seiten 760 und 761)",
    "Papula Band 1, IV, zu Abschnitt 1: Aufgabe 1 (Seite 426, Lösung Seite 778)",
    "Papula Band 1, IV, zu Abschnitt 2: Aufgabe 1 (Seite 426, Lösung Seite 778)",
])

_diy("SW3.DIY", [
    "Papula Band 1, Kapitel IV, Abschnitt 1.3 (Seiten 340 – 341)",
    "Papula Band 1, Kapitel IV, Abschnitte 2.1 – 2.7 (Seiten 343 – 357)",
], [
    "Papula Band 1, Kapitel IV, zu Abschnitt 2: Aufgaben 1 und 2 (Seite 426)",
    "3 selbstgewählte Teilaufgaben aus Aufgabe 3 (Seite 426)",
    "3 selbstgewählte Teilaufgaben aus Aufgabe 4 (Seite 427)",
    "3 selbstgewählte Teilaufgaben aus Aufgabe 5 (Seite 427)",
    "3 selbstgewählte Teilaufgaben aus Aufgabe 6 (Seite 427)",
    "Aufgaben 7 – 9 (Seiten 427 – 428)",
])

_diy("SW4.DIY", [
    "Papula Kapitel III: Erste Ableitung, Monotonie — Abschnitt 2.3, Seiten 154 – 157 "
    "(14. und 16. Aufl.); Abschnitt 2.5, Seiten 159 – 163 (14. und 16. Aufl.)",
    "Papula Kapitel IV: Zweite Ableitung, Krümmungsverhalten (ohne Krümmung und "
    "Krümmungskreis einer Kurve) — Abschnitt 2.11, Seiten 352 – 353 (14. Aufl.), "
    "364 – 365 (16. Aufl.); Abschnitt 3.3, Seiten 371 – 374 (14. Aufl.), "
    "383 – 386 (16. Aufl.)",
    "Papula Kapitel IV: Kritische Punkte, Minima und Maxima — Abschnitt 3.4.1 – 3.4.2, "
    "Seiten 382 – 388 (14. Aufl.), 394 – 402 (16. Aufl.)",
], [
    "Kapitel III, Abschnitt 2: Aufgaben 3 a) – 3 f); Abschnitt 3: Aufgaben 5 a) und 5 b) — "
    "Seite 311 (14. Aufl.), 323 (16. Aufl.), Lösungen Seite 745 (14. Aufl.), 757 (16. Aufl.)",
    "Kapitel IV, Abschnitt 2: Aufgaben 6 a) – f), 15 a) – f), 16 a) – 16 c) — "
    "Seiten 415 – 417 (14. Aufl.), 427 – 429 (16. Aufl.); Lösungen Seite 770 (14. Aufl.), "
    "782 – 785 (16. Aufl.)",
    "Kapitel IV, Abschnitt 3: Aufgabe 5) — Seite 418 (14. Aufl.), 430 (16. Aufl.); "
    "Lösung Seite 775 (14. Aufl.), 789 (16. Aufl.)",
    "Kapitel IV, Abschnitt 3: Aufgaben 11), 12 a) – 12 f) — Seite 419 (14. Aufl.), "
    "431 (16. Aufl.); Lösungen Seite 777 (14. Aufl.), 791 (16. Aufl.)",
])

_diy("SW5.DIY", [
    "Newton-Verfahren: Studyflix, Wikipedia, Daniel Jung (YouTube)",
    "Papula Band 1, Kapitel IV: Seiten 406 – 413 (14. Aufl.), 418 – 425 (16. Aufl.), "
    "ohne Konvergenzkriterien",
    "Bisektion: Wikipedia",
    "Numerische Differentiation und Fehlerordnung: Wikipedia",
], [
    "Papula Band 1, Kapitel IV, Abschnitt 3: Aufgabe 27 c) — Seite 421 (14. Aufl.), "
    "433 (16. Aufl.); Lösung Seite 786 (14. Aufl.), 800 (16. Aufl.)",
])

_diy("SW6.DIY", [
    "Höhere Ableitungen: Papula Band 1, Kapitel IV, Abschnitt 2.11 — Seiten 352 – 353 und "
    "388 – 393 (14. Aufl.), 364 – 365 und 400 – 405 (16. Aufl.)",
    "Kurvendiskussion: Papula Band 1, Kapitel IV, Abschnitt 3.6 — Seiten 400 – 406 (14. Aufl.), "
    "412 – 418 (16. Aufl.)",
    "Asymptoten und Polstellen: Papula Band 1, Kapitel III, Abschnitt 6.3 — Seiten 218 – 221 "
    "(14. Aufl.), 219 – 222 (16. Aufl.)",
    "Taylor- und MacLaurin-Polynome: Papula Band 1, Kapitel VI, Abschnitt 3 bis 3.2.3 — "
    "Seiten 597 – 609 (14. Aufl.), 609 – 621 (16. Aufl.)",
], [
    "Höhere Ableitungen: Kapitel IV, Abschnitt 2, Aufgabe 16 — Seite 417 (14. Aufl.), "
    "429 (16. Aufl.); Lösungen Seite 784 (16. Aufl.)",
    "Kurvendiskussion: Kapitel IV, Abschnitt 3, selbstausgesuchte Aufgaben aus 24 a) – 24 g) — "
    "Seite 420 (14. Aufl.), 432 (16. Aufl.); Lösungen Seiten 794 – 797 (16. Aufl.)",
    "Taylor- und MacLaurin-Polynome: Kapitel VI, Abschnitt 3, Aufgaben 1 c), 5 b), 5 c) und 6) — "
    "Seiten 635 – 636 (14. Aufl.), 647 – 648 (16. Aufl.); Lösungen Seiten 827 – 828 (16. Aufl.)",
])

_diy("SW7.DIY", [
    "Optimierungsaufgaben: Papula Band 1, Kapitel IV, Abschnitt 3.5 — Seiten 394 – 396 (14. Aufl.), "
    "406 – 408 (16. Aufl.)",
    "MathemaTrick-Video zu Optimierungsaufgaben (Link auf der Folie)",
    "StudyHelp-Seite zu Optimierungsaufgaben (Link auf der Folie)",
], [
    "Papula Band 1, Kapitel IV, zu Abschnitt 3: Aufgabe 20 — Seite 420 (14. Aufl.), 432 (16. Aufl.); "
    "Lösungen Seite 779 (14. Aufl.), 793 (16. Aufl.)",
])

_diy("SW8.DIY", [
    "Papula Band 1, Kapitel V, Abschnitt 1 — Seiten 422 – 426 (14. Aufl.), 434 – 438 (16. Aufl.)",
    "Papula Band 1, Kapitel V, Abschnitt 2 — Seiten 426 – 436 (14. Aufl.), 438 – 448 (16. Aufl.)",
], [
    "Papula Band 1, Kapitel V, zu Abschnitt 1 bis 7: Aufgaben 1 a), b), g) und h) — Seite 559 (14. Aufl.), "
    "571 (16. Aufl.); Lösungen Seite 787 (14. Aufl.), 801 (16. Aufl.)",
    "Papula Band 1, Kapitel V, zu Abschnitt 1 bis 7: Aufgaben 3 a), b) und f) — Seite 560 (14. Aufl.), "
    "572 (16. Aufl.); Lösungen Seite 787 – 788 (14. Aufl.), 810 – 802 (16. Aufl.)",
])

_diy("SW10.DIY", [
    "Papula Band 1, Kapitel V, Abschnitt 8 (Integrationsregeln, Substitution) — Seiten 453 – 461 (14. Aufl.), "
    "465 – 473 (16. Aufl.)",
], [
    "Drei selbstgewählte Aufgaben aus 1 a) – 1 o) — Seite 562 (14. Aufl.), 574 (16. Aufl.); "
    "Lösungen Seiten 789 ff. (14. Aufl.), 803 ff. (16. Aufl.)",
    "Aufgaben 2) und 3) — Seite 562 (14. Aufl.), 574 (16. Aufl.); Lösungen Seite 791 (14. Aufl.), 805 (16. Aufl.)",
])

_diy("SW11.DIY", [
    "Papula Band 1, Kapitel V, Abschnitt 8.2 (Partielle Integration) — Seiten 462 – 468 (14. Aufl.), "
    "474 – 480 (16. Aufl.)",
    "Papula Band 1, Kapitel V, Abschnitt 9 (Uneigentliche Integrale) — Seiten 487 – 495 (14. Aufl.), "
    "499 – 507 (16. Aufl.)",
    "Papula Band 1, Kapitel V, Abschnitt 10.2.2 (Flächeninhalt zwischen zwei Kurven) — Seiten 506 – 512 "
    "(14. Aufl.), 518 – 524 (16. Aufl.)",
], [
    "Zu Abschnitt 8: drei selbstgewählte Aufgaben aus 5 a) – 5 f) — Seite 562 (14. Aufl.), 574 (16. Aufl.); "
    "Lösungen Seiten 792 ff. (14. Aufl.), 806 ff. (16. Aufl.)",
    "Zu Abschnitt 9: Aufgaben 1 a) – 1 c), 4 a) und 4 b) — Seiten 564 – 565 (14. Aufl.), 576 – 577 (16. Aufl.); "
    "Lösungen Seiten 798 ff. (14. Aufl.), 812 ff. (16. Aufl.)",
    "Zu Abschnitt 10: Aufgaben 6) und 7) — Seiten 565 – 566 (14. Aufl.), 577 – 578 (16. Aufl.); "
    "Lösungen Seiten 800 ff. (14. Aufl.), 814 – 815 (16. Aufl.)",
])

_diy("SW13.DIY", [
    "Papula Band 1, Kapitel V, Abschnitt 8.4 (Numerische Integration) — Seiten 475 – 487 (14. Aufl.), "
    "487 – 499 (16. Aufl.)",
    "http://www.tm-mathe.de/Themen/html/numintcotes.html",
    "https://www.youtube.com/watch?v=wdCjKdbejIg",
    "https://www.youtube.com/watch?v=-2n3ztlIpaw",
], [
    "Zu Abschnitt 8: Aufgaben 13) und 14) — Seite 564 (14. Aufl.), 576 (16. Aufl.); "
    "Lösungen Seiten 811 – 812 (16. Aufl.)",
])

_diy("SW12.DIY", [
    "Papula Band 1, Kapitel V, Abschnitt 10.2 (Flächenberechnung) — Seiten 501 – 505 (14. Aufl.), "
    "513 – 524 (16. Aufl.)",
    "Papula Band 1, Kapitel V, Abschnitt 10.3 (Volumina von Rotationskörpern) — Seiten 512 – 518 (14. Aufl.), "
    "524 – 530 (16. Aufl.)",
    "Papula Band 1, Kapitel V, Abschnitt 10.4 (Bogenlänge) — Seiten 518 – 520 (14. Aufl.), 530 – 532 (16. Aufl.)",
    "Papula Band 1, Kapitel V, Abschnitt 10.5 (Mantelfläche von Rotationskörpern) — Seiten 521 – 525 "
    "(14. Aufl.), 533 – 537 (16. Aufl.)",
], [
    "Zu Abschnitt 10: Aufgabe 5) — Seite 565 (14. Aufl.), 577 (16. Aufl.); Lösung Seite 800 (14. Aufl.), 814 (16. Aufl.)",
    "Zu Abschnitt 10: Aufgaben 11), 12) und 13) — Seite 566 (14. Aufl.), 578 (16. Aufl.); "
    "Lösung Seite 802 (14. Aufl.), 816 (16. Aufl.)",
    "Zu Abschnitt 10.4: Aufgaben 15) und 16) — Seite 566 (14. Aufl.), 578 (16. Aufl.); "
    "Lösungen Seite 802 – 803 (14. Aufl.), 816 – 817 (16. Aufl.)",
    "Zu Abschnitt 10: Aufgaben 18) und 20) — Seiten 566 – 567 (14. Aufl.), 578 – 579 (16. Aufl.); "
    "Lösungen Seite 803 (14. Aufl.), 817 (16. Aufl.)",
])

_diy("SW9.DIY", [
    "Papula Band 1, Kapitel V, Abschnitte 3 – 4 (Unbestimmtes Integral, Hauptsatz) — Seiten 436 – 445 "
    "(14. Aufl.), 448 – 456 (16. Aufl.)",
    "Papula Band 1, Kapitel V, Abschnitte 5 und 6 (Berechnung bestimmter Integrale mit dem Hauptsatz) — "
    "Seiten 446 – 453 (14. Aufl.), 456 – 461 (16. Aufl.)",
    "Zusatz: Wikipedia-Artikel zum Fundamentalsatz der Analysis und die Hauptsatzkantate "
    "(Links auf der Folie, Seite 13)",
], [
    "Papula Band 1, Kapitel V, zu Abschnitt 1 bis 7: Aufgaben 1 c), 1 d) und 2 c) — Seite 559 (14. Aufl.), "
    "571 (16. Aufl.); Lösungen Seite 787 (14. Aufl.), 801 (16. Aufl.)",
    "Papula Band 1, Kapitel V, zu Abschnitt 1 bis 7: Aufgaben 3 c) – 3 e), 6 a), 8) und 10) — "
    "Seiten 560 – 561 (14. Aufl.), 572 – 573 (16. Aufl.); Lösungen Seiten 787 – 879 (14. Aufl.), "
    "801 – 803 (16. Aufl.). TODO: »879« steht so auf der Folie, vermutlich ein Tippfehler",
])


# ==========================================================================
# Zugriff
# ==========================================================================

_LOWER = {k.lower(): k for k in EXERCISES}


def _wochen() -> list[str]:
    out: list[str] = []
    for e in EXERCISES.values():
        if e.week not in out:
            out.append(e.week)
    return out


def liste(week: str | None = None) -> Liste:
    """
    Alle Aufgabenschlüssel in der Reihenfolge der Folien, auf Wunsch nur
    einer Woche (`liste("SW2")`). Die Leseliste „Do It Yourself“ steht
    jeweils am Ende (`SW2.DIY`).
    """
    keys = list(EXERCISES)
    if week:
        w = str(week).upper().strip()
        if w.isdigit():
            w = "SW" + w
        if w not in _wochen():
            raise KeyError(f"Woche '{week}' gibt es nicht. Möglich: {', '.join(_wochen())}")
        keys = [k for k in keys if EXERCISES[k].week == w]
    return Liste(keys)


def _unbekannt(key: str) -> KeyError:
    text = str(key).strip()
    weeks = _wochen()
    if text.upper() in weeks:
        return KeyError(f"'{key}' ist eine Woche, keine Aufgabe. "
                        f"liste('{text.upper()}') zeigt die Aufgaben.")
    pool = list(EXERCISES)
    low = text.lower()
    near = [k for k in pool if k.lower().startswith(low)]
    for n in difflib.get_close_matches(low, [k.lower() for k in pool], n=5, cutoff=0.6):
        if _LOWER[n] not in near:
            near.append(_LOWER[n])
    near = near[:5]
    if not near:
        head = text.upper().split(".")[0]
        near = [k for k in pool if k.upper().startswith(head)][:6]
    if not near:
        near = pool[:6]
    return KeyError(f"Aufgabe '{key}' gibt es nicht. Gemeint war vielleicht: "
                    f"{', '.join(near)}. (liste() zeigt alle.)")


def aufgabe(key: str) -> Exercise:
    """Eine Aufgabe mit ihren Daten. Gross-/Kleinschreibung ist egal."""
    if key in EXERCISES:
        return EXERCISES[key]
    real = _LOWER.get(str(key).strip().lower())
    if real is None:
        raise _unbekannt(key)
    return EXERCISES[real]


# ==========================================================================
# Rechnen
# ==========================================================================

class TripleProductResult(Result):
    """Produktregel für drei Faktoren, allgemein hergeleitet (Folie 13)."""

    title = "Produktregel mit drei Faktoren"

    def __init__(self):
        super().__init__()
        self.summary = "(f·g·h)' = f'·g·h + f·g'·h + f·g·h'"
        self.steps = [
            Step("Zwei Faktoren zusammenfassen",
                 "Man fasst $f\\cdot g$ als einen Faktor auf und wendet die "
                 "Produktregel für zwei Faktoren an.",
                 [("(f·g·h)'", r"\left(\left(f\cdot g\right)\cdot h\right)'")],
                 rule="Produktregel"),
            Step("Äussere Produktregel",
                 "Die Ableitung wandert von $(f\\cdot g)$ zu $h$.",
                 [("", r"\left(f\cdot g\right)'\cdot h + \left(f\cdot g\right)\cdot h'")],
                 rule="Produktregel"),
            Step("Innere Produktregel",
                 "Jetzt $(f\\cdot g)'$ selbst nach der Produktregel.",
                 [("", r"\left(f'\cdot g + f\cdot g'\right)\cdot h + f\cdot g\cdot h'")],
                 rule="Produktregel"),
            Step("Ausmultiplizieren",
                 "In jedem Summanden ist genau ein Faktor abgeleitet.",
                 [("(f·g·h)'", r"f'\cdot g\cdot h + f\cdot g'\cdot h + f\cdot g\cdot h'")],
                 note="Auch hier wandert die Ableitung von einem Faktor zum anderen. "
                      "Bei vier Faktoren p·q·r·s gibt es entsprechend vier Summanden."),
        ]
        self.highlights = [("(f·g·h)'", r"f'\cdot g\cdot h + f\cdot g'\cdot h + f\cdot g\cdot h'")]
        self.expr = None


def _lookup():
    """Alle Verfahren, die als `method` vorkommen dürfen."""
    from ..rechnen import (analysis, derivative, integration, kurve, limits, numerik, optimierung,
                           reihen, stammfunktion, steigung, substituieren, partiell, uneigentlich,
                           anwendungen, numint)
    table = {}
    for mod in (steigung, limits, derivative, analysis, numerik, kurve, reihen, optimierung,
                integration, stammfunktion, substituieren, partiell, uneigentlich, anwendungen, numint):
        for name in dir(mod):
            if not name.startswith("_") and callable(getattr(mod, name)):
                table[name] = getattr(mod, name)
    table["triple_product"] = lambda **kw: TripleProductResult()
    return table


#: Welche Einträge aus `data` als Positionsargumente an das Verfahren gehen.
_ARGS: dict[str, list[str]] = {
    "slope": ["P1", "P2"],
    "line_through": ["P1", "P2"],
    "secant": ["f", "x1", "x2"],
    "secant_h": ["f", "x0", "h"],
    "tangent": ["f", "x0"],
    "tangent_slope": ["f", "x0"],
    "derivative_by_definition": ["f"],
    "limit": ["f", "x0"],
    "limit_infinity": ["f"],
    "continuity": ["f", "x0"],
    "diff": ["f"],
    "diff_at": ["f", "x0"],
    "diff_product": ["f", "g"],
    "diff_quotient": ["f", "g"],
    "diff_chain": ["outer", "inner"],
    "diff_inverse": ["f"],
    "rule_table": [],
    "monotony": ["f"],
    "critical_points": ["f"],
    "curvature": ["f"],
    "extrema": ["f"],
    "inflection_points": ["f"],
    "curve_discussion": ["f"],
    "bisection": ["f", "a", "b"],
    "newton": ["f", "x0"],
    "numeric_diff": ["f", "x0"],
    "diff_error_table": ["f", "x0"],
    "curve_basics": ["f"],
    "higher_order_test": ["f", "x0"],
    "taylor": ["f", "x0", "n"],
    "maclaurin": ["f", "n"],
    "curve_sketch": ["f"],
    "optimize": ["target", "constraint"],
    "rectangle_sums": ["f", "a", "b", "n"],
    "integral_by_limit": ["f", "a", "b"],
    "faulhaber": ["p"],
    "definite_integral": ["f", "a", "b"],
    "integral_properties": ["f", "a", "b"],
    "area_function": ["f", "a"],
    "antiderivative": ["f"],
    "fundamental_theorem": ["f", "a", "b"],
    "by_parts": ["f"],
    "by_parts_cycle": ["f"],
    "parts_recursion": ["n"],
    "improper_integral": ["f", "a", "b"],
    "area_between": ["f", "g"],
    "rotation_volume": ["f", "a", "b"],
    "arc_length": ["f", "a", "b"],
    "quadrature": ["f", "a", "b"],
    "monte_carlo": ["f", "a", "b"],
    "surface_area": ["f", "a", "b"],
    "substitution": ["f", "u"],
    "substitution_inverse": ["f", "x_of_t", "a", "b", "t_limits"],
    "triple_product": [],
}


def loese(key: str, **kw):
    """
    Rechnet eine Aufgabe durch und gibt das Ergebnis von anakit zurück.

    Gedacht zum Kontrollieren, nachdem du selbst gerechnet hast — der
    Rechenweg ist dieselbe Abfolge, die auf dem Papier stünde.

        loese("SW1.4")                       # Sekante mit x0 = 1, h = 1/2
        loese("SW1.5a", variant="h")         # andere Variante des Grenzwerts
        loese("SW2.2", decimal=True)         # Dezimalzahlen statt Brüchen

    Weitere Schlüsselwörter überschreiben die Optionen der Aufgabe und gehen
    an das Verfahren. Mit `decimal=True` wird das Ergebnis dezimal angezeigt.
    """
    ex = aufgabe(key)
    if isinstance(ex, Reading):
        raise ValueError(
            f"{ex.key} ist eine Leseliste, keine Rechenaufgabe. Die Aufgaben "
            "stehen in Papula bzw. Hughes-Hallet; sie sind hier nicht abgedruckt "
            "und haben keine Lösung im Paket. aufgabe('" + ex.key + "') zeigt die Seiten.")
    decimal = kw.pop("decimal", False)
    table = _lookup()
    if ex.method not in table or ex.method not in _ARGS:
        raise ValueError(f"Für '{ex.method}' gibt es noch keinen Rechenweg")
    args = [ex.data[name] for name in _ARGS[ex.method]]
    options = dict(ex.data.get("kwargs", {}))
    options.update(kw)
    result = table[ex.method](*args, **options)
    if decimal and hasattr(result, "as_decimal"):
        result.as_decimal()
    return result


def loese_alle(week: str | None = None) -> dict:
    """
    Rechnet alle Rechenaufgaben (einer Woche) durch — gedacht für Tests.

    Gibt {Schlüssel: Ergebnis} zurück. Wirft den ersten Fehler mit dem
    Aufgabenschlüssel in der Meldung weiter.
    """
    out = {}
    for key in liste(week):
        if isinstance(EXERCISES[key], Reading):
            continue
        try:
            out[key] = loese(key)
        except Exception as exc:  # pragma: no cover - nur für die Fehlersuche
            raise RuntimeError(f"{key}: {type(exc).__name__}: {exc}") from exc
    return out
