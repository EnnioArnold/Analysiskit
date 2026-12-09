# anakit

Analysis mit nachvollziehbarem Rechenweg, gebaut zum Modul ANA-G der HSLU.
Deckt die Semesterwochen 1 bis 9 ab:

| Woche | Thema | Modul |
|-------|-------|-------|
| SW1 | Sekanten und Tangenten | `rechnen/steigung.py` |
| SW2 | Grenzwerte und Stetigkeit | `rechnen/limits.py` |
| SW3 | Ableitungsregeln | `rechnen/derivative.py` |
| SW4 | Monotonie, Extrema, Krümmung, Kurvendiskussion | `rechnen/analysis.py` |
| SW5 | Numerische Mathematik I: Bisektion, Newton, numerisch Differenzieren | `rechnen/numerik.py` |
| SW6 | Höhere Ableitungen: Sonderfälle, Funktionsüberblick, Taylor/MacLaurin | `rechnen/kurve.py`, `rechnen/reihen.py` |
| SW7 | Optimierung (Zielfunktion, Nebenbedingung); Kurvendiskussion wie im Unterricht | `rechnen/optimierung.py`, `curve_sketch` in `rechnen/kurve.py` |
| SW8 | Bestimmtes Integral: Rechtecksummen, Grenzwert der Obersumme, Faulhaber | `rechnen/integration.py` |
| SW9 | Unbestimmtes Integral, Flächenfunktion, Hauptsatz | `rechnen/stammfunktion.py` |
| SW10 | Integrationsregeln I: Substitution (bestimmt, unbestimmt, x = φ(t)) | `rechnen/substituieren.py` |
| SW11 | Partielle Integration, uneigentliche Integrale, Fläche zwischen Graphen | `rechnen/partiell.py`, `rechnen/uneigentlich.py`, `rechnen/anwendungen.py` |
| SW12 | Anwendungen: Flächeninhalt (orientiert/absolut), Volumen, Bogenlänge, Mantelfläche | `rechnen/anwendungen.py` |
| SW13 | Numerische Integration: Rechteck-, Trapez-, Simpson-Regel, Monte Carlo | `rechnen/numint.py` |

## Installieren

Nötig ist nur Python mit SymPy und NumPy. Für die Zeichnungen und die App
kommt dazu:

```bash
pip install -r requirements.txt      # sympy, numpy, matplotlib, plotly, PySide6
pip install manimgx                  # Animationen, freiwillig (Python 3.13+)
```

manimgx rendert auf der GPU und schreibt das MP4 ohne ffmpeg. Als Rückfall
geht Manim CE (`brew install cairo pango pkg-config ffmpeg`, `pip install manim`).
Die Videos kommen im ruhigen Canvas/Tinte-Look (siehe »Design«); `style="3b1b"` bleibt möglich.

Der Ordner `anakit/` liegt neben deinen Wochen-Ordnern. Aus einem
Notebook in `Week 3/` heraus:

```python
import sys
sys.path.insert(0, '..')
import anakit as ak

ak.tangent("1/x", 1)                       # y = 2 - x
ak.limit("(x^2-1)/(x-1)", 1)               # 2
ak.diff("ln(x^2+1)")                       # Kettenregel, Schritt für Schritt
ak.curve_discussion("x^5-7x^4+10x^3+18x^2-27x-27")
ak.newton("x^2-1.5", 3)                    # SW5: ≈ 1.2247448713915890
ak.maclaurin("exp(x)", 4)                  # SW6: 1 + x + x²/2 + x³/6 + x⁴/24
ak.curve_basics("x^2/(x-1)")               # SW6: Pol bei 1, Asymptote y = x + 1
```

`^` bedeutet Potenz, `3x` bedeutet `3*x`, abschnittsweise Funktionen
schreibst du als `x^2 if x<1 else 2-x`. Jedes Ergebnis zeigt sich im Notebook
von selbst; `.as_decimal()` schaltet auf Dezimalzahlen um, `.latex()` liefert
den Rechenweg für eine Abgabe, `.figure()` die Zeichnung.

## Aufbau

![Notebook und Fenster rechnen mit demselben Modul](docs/architektur.svg)

Notebook und Fenster teilen sich den Rechenkern, darum können ihre Ergebnisse
nicht auseinanderlaufen.

```
app/        das Fenster (anakit_qt.py)
rechnen/    Rechenkern: core, render und je Semesterwoche steigung, limits,
            derivative, analysis, numerik, kurve, reihen, optimierung, integration, stammfunktion
grafik/     Zeichnungen (plots) und Animationen (anim)
aufgaben/   Übungsaufgaben (exercises) und Vorlagen zum Selbstprüfen (uebung)
docs/       Architektur-Diagramm
tests/      ein Testskript je Modul
```

Im Notebook bleiben die kurzen Namen: `import anakit as ak`,
`from anakit.exercises import liste`, `anakit.anim` und so weiter laufen
unverändert.

## Genauigkeit

Gerechnet wird exakt mit SymPy: `1/3` bleibt `1/3`, `sqrt(2)` bleibt
`sqrt(2)`. Jeder Schritt nennt seine Regel (Produktregel, Kettenregel, …),
und das Ergebnis wird am Ende gegen `sympy.diff` geprüft.

In den Folien zu SW2 sind die Vorzeichen von `tan` bei π/2 vertauscht
dargestellt (von rechts ist der Grenzwert −∞). anakit rechnet richtig und
sagt es im Rechenweg.

## Woche 5 und 6

```python
ak.bisection("x^2-1.5", 1, 4, tol=1e-6)       # Intervall halbieren, Zeile je Schritt
ak.newton("x^3-5", 3, numerisch=True)         # f' zentral genähert, wie im Notebook
ak.numeric_diff("exp(x)", 1, kind="vorwaerts")# ohne h: optimale Schrittweite √ε
ak.diff_error_table("exp(x)", 1, "zentral")   # Fehler gegen h = 10⁻¹ … 10⁻¹⁶
ak.higher_order_test("x^4", 0)                # erste Ableitung ≠ 0 hat k = 4 → Minimum
ak.taylor("ln(x)", 1, 3).polynomial           # Taylor-Polynom um x₀ = 1
```

SW5 rechnet bewusst mit Gleitkommazahlen (darum geht es in der Woche);
nur f′ für das Newton-Verfahren und der Vergleichswert f′(x₀) sind exakt.
Die Folien zu SW5 und SW6 rechnen keine Beispiele vor: SW5.1 bis SW5.4
stammen aus den Notebooks der Vorlesung, die übrigen Aufgaben dieser Wochen
sind eigene Beispiele (im Titel gekennzeichnet) und in `tests/` nachgerechnet.

## Woche 7 und 8

```python
ak.curve_sketch("-1/6 x^4 + 2/3 x^3 + 2")      # Ablauf wie im Unterricht: Sattelpunkt (0/2), Max (3/13/2), WP (2/14/3)
ak.optimize("r^2*pi*h", "R^2 = r^2 + (h/2)^2", eliminate="r^2", var="h", domain=(0, "2R"))   # h = 2R/√3
ak.optimize("(4-x)*(4+2x-x^2)", var="x")       # Holzstück: x = 2 − (2/3)√6
ak.integral_by_limit("x^2", 1, 2)              # Ō(n) = 7/3 + 3/(2n) + 1/(6n²) → 7/3
ak.rectangle_sums("x^2", 1, 2, [4, 10, 100])   # Ober-/Untersumme je n
ak.faulhaber(3)                                # n⁴/4 + n³/2 + n²/4
```

Die Kurvendiskussion `curve_sketch` folgt den Notizen aus SW7: f′ = 0 ∧ f″ < 0 Maximum,
f″ > 0 Minimum, f′ = 0 ∧ f″ = 0 ∧ f‴ ≠ 0 Sattelpunkt, f′ ≠ 0 ∧ f″ = 0 ∧ f‴ ≠ 0 Wendepunkt.
Auf Folie 10 von SW8 stehen x₂ und B(x₁) als 3.3630; richtig ist 3.6330 (Zahlendreher), anakit
rechnet richtig. Die Datei `DMATH-ALGO-Serie07.pdf` im Ordner Week 7 gehört zu DMAT und wurde nicht verwendet.

## Woche 9

```python
ak.fundamental_theorem("x^2", 1, 2)       # F' = f, dann F(b) − F(a) = 7/3
ak.area_function("2x", 0, 1)              # F₀ = x², F₁ = x² − 1, Differenz = 1 (const.)
ak.antiderivative("x^2")                  # ∫ x² dx = x³/3 + C
ak.integral_properties("x^2", 0, 3, 1)    # Additivität, Vorzeichen, Grenzen vertauschen
ak.plot_area_function("x^2", 0, 2)        # f mit Fläche und Flächenfunktion F
```

Die Folien zu SW9 sind kurz und rechnen keine Beispiele vor; alle Aufgaben SW9.1 bis
SW9.6 sind eigene Beispiele (im Titel gekennzeichnet) und in `tests/` nachgerechnet.
Die Stammfunktion bestimmt SymPy, Integrationsregeln sind nicht Stoff der Folien. Der Hauptsatz
verlangt stetiges f: bei einer Polstelle im Intervall meldet anakit das, statt F(b) − F(a) zu rechnen.
Auf der letzten Folie (Do It Yourself) steht bei den Lösungen »Seiten 787 – 879 (14. Aufl.)«,
vermutlich ein Tippfehler; anakit gibt es wie gedruckt wieder (`SW9.DIY`).
Zu SW9 gibt es keine Animation: die Folien zeigen nur Formeln und Herleitungen, und die
Zeichnung der Flächenfunktion zeigt den Zusammenhang F′ = f bereits.

## Woche 10

```python
ak.substitution("x cos(x^2)", "x^2")                  # ½ sin(x²) + C
ak.substitution("x sqrt(1+x^2)", "1+x^2", 0, 1)       # u(0) = 1, u(1) = 2, (√8 − 1)/3
ak.substitution("e^x/(e^x+5)", "e^x+5")               # ln(eˣ + 5) + C
ak.substitution_inverse("sqrt(1-x^2)", "sin(t)", 0, 1, (0, "pi/2"))   # Viertelkreis: π/4
ak.plot_substitution("x sqrt(1+x^2)", "1+x^2", 0, 1)  # f(x) und h(u) mit gleicher Fläche
```

Aufgaben SW10.1 bis SW10.5 sind die Beispiele der Folien, SW10.6 bis SW10.9 stammen aus den
Notizen aus dem Unterricht (u = x² + 1, sin(2x + 3), sin⁵(2x)cos(2x), cos x/(1 + 4 sin² x)).
Das Modul heisst `substituieren` (nicht `substitution`, sonst überschreibt der Alias die Funktion).
Zu SW10 gibt es keine Animation und noch keine Seite in der App (TODO: App-Seite).

## Woche 11

```python
ak.by_parts("x e^x")                       # (x − 1)eˣ + C, mit Probe
ak.by_parts("x^2 cos(x)")                  # zwei Durchgänge: (x² − 2) sin x + 2x cos x + C
ak.by_parts_cycle("cos(x)^2")              # Sackgasse mit Ausweg: ½ (x + sin x cos x)
ak.by_parts("ln(x)", a=1, b=5)             # Rechentrick ·1: 5 ln 5 − 4
ak.parts_recursion(3)                      # Iₙ = xⁿeˣ − n·Iₙ₋₁, I₃ = (x³ − 3x² + 6x − 6)eˣ
ak.improper_integral("1/x^3", 1, "oo")     # konvergent, 1/2   (1/x: divergent)
ak.improper_integral("1/sqrt(1-x)", 0, 1)  # Polstelle an der Grenze, 2
ak.area_between("x^3-4x", "x^2+2x")        # Schnittpunkte −2, 0, 3; A = 253/12
ak.plot_improper("1/x^3", 1, "oo"); ak.plot_area_between("x^3-4x", "x^2+2x")
```

SW11.1 bis SW11.10 sind die Beispiele der Folien, SW11.11 (∫ von −∞ bis 1 von x² eˣ = e) stammt aus
den Notizen. Nicht umgesetzt (TODO): Polstelle im Innern des Intervalls, Pole an beiden Grenzen,
zyklische Fälle wie ∫ eˣ sin x. Die Rechnung zur Arbeit im Gravitationsfeld in den Notizen
(Notiz «nicht Prüfungsstoff») ist nicht aufgenommen. `area_between` gehört auch zu SW12
(Fläche zur x-Achse mit g = 0, orientiert gegen absolut).
Zu SW11 gibt es keine Animation und noch keine Seite in der App (TODO: App-Seite).

## Woche 12

```python
ak.area_between("sin(x)", 0, 0, "2*pi")       # Flächeninhalt 4, orientiert (.oriented) 0
ak.rotation_volume("x", 0, 1)                  # Kegel: V = π ∫ f² dx = π/3
ak.rotation_volume("x^2", 0, 2, "y")           # um die y-Achse: V = π ∫ x² dy = 8π
ak.arc_length("2/3 x^(3/2)", 0, 3)             # s = ∫ √(1 + f'²) dx = 14/3
ak.surface_area("sqrt(1-x^2)", -1, 1)          # Kugel: M = 2π ∫ f √(1 + f'²) dx = 4π
ak.plot_rotation("x^2", 0, 2, "y")             # Schnitt durch den Rotationskörper
```

Die Folien zu SW12 nennen nur die Themen mit den Papula-Seiten (Fläche, Volumen um x- und y-Achse,
Bogenlänge, Mantelfläche) und rechnen nichts vor; die Formeln sind die aus Papula Band 1, V.10, alle Aufgaben
SW12.1 bis SW12.10 sind eigene Beispiele (Kegel, Kugel, Paraboloid), in `tests/` mit Geometrie nachgerechnet.
Um die y-Achse gilt Papulas Form (Körper zwischen Kurve und y-Achse, f streng monoton, a ≥ 0). Hat
√(1 + f'²) keine Stammfunktion (z. B. sin), gibt anakit eine Näherung aus und kennzeichnet sie.
TODO: ich konnte die Papula-Formeln nicht im Buch gegenprüfen; falls dort eine andere Form für die
y-Achse steht, bitte vergleichen. Keine Animation und noch keine App-Seite (TODO).

### SW13: Numerische Integration

```python
ak.quadrature("(1-exp(-x))/x", 1, 2, 10, "trapez")    # Notizen: h (½ Σ₁ + Σ₂) ≈ 0.52
ak.quadrature("(1-exp(-x))/x", 1, 2, 8, "simpson")    # Notizen: h/3 (Σ₁ + 4Σ₂ + 2Σ₃) ≈ 0.522
ak.quadrature("sqrt(1+sin(x)^2)", 0, "pi/2", 10, "simpson")  # Bogenlänge cos ≈ 1.91
ak.quadrature("x", 0, 1, 4, "rechteck")               # h (y₁ + … + yₙ) = 0.625
ak.monte_carlo("sqrt(x)", 0, 1, 10000)                # ≈ 2/3, Fehler ~ 1/√N
ak.plot_quadrature("(1-exp(-x))/x", 1, 2, 8, "simpson")
```

Formeln von den Folien (h = (b − a)/n, xₖ = a + k h, yₖ = f(xₖ)); Rechenweg mit Wertetabelle und
Teilsummen Σ₁, Σ₂, Σ₃ wie in den Notizen, dazu der Fehler gegen ∫ₐᵇ f dx. `n` zählt wie auf der Folie
die Streifen (Simpson: n gerade); die Notizen zählen Doppelstreifen, 4 Doppelstreifen sind also n = 8.
Gerechnet wird mit float wie in SW5. Newton-Cotes steht auf der Folie nur als Ausblick (in Klammern)
und ist nicht umgesetzt. App-Seite «Numerische Integration», keine Animation.

## Die Übungsaufgaben

```python
from anakit.exercises import liste, aufgabe, loese

liste('SW3')          # welche es gibt
aufgabe('SW3.2')      # die Angabe
loese('SW3.2')        # durchgerechnet
```

Enthalten sind alle Rechenaufgaben und Beispiele der Folien. Die Aufgaben aus
Papula und Hughes-Hallet stehen nur als Leseliste (`SWn.DIY`) mit Seitenzahlen
da.

**Zum Selbstprogrammieren** gibt es zwei Prüfstände ohne Musterlösung:

```python
from anakit.uebung import vorlage_ableitung, pruefe_ableitung
print(vorlage_ableitung())

def meine_ableitung(f, x):
    ...

pruefe_ableitung(meine_ableitung)     # ebenso: vorlage_extrema(), pruefe_extrema()
```

## Design

Fenster, Zeichnungen und Videos teilen sich ein Gestaltungssystem, das in
`grafik/design.py` steht (Farben, Radien, Schriften, Abstände; eine Stelle).
Vorlage ist eine unabhängige Analyse des ElevenLabs-Designsystems
(Quelle: getdesign.md, ElevenLabs DESIGN.md), nicht dessen Code oder Assets.

- Heller Off-White-Canvas `#f5f5f5`, warme Tinte `#292524`/`#0c0a09`, weisse Karten mit
  Haarlinie `#e7e5e4` und 16 px Radius, Pillen-Buttons, Eingaben mit 8 px Radius.
- Pastell-Orbs (mint, peach, lavender, sky, rose) nur als weiche Atmosphäre hinter
  Seitenkopf, leeren Zuständen und Videohintergrund, nie als Füllung von Bedienelementen.
- Bedeutung bleibt unterscheidbar: Tinte = f, Grau = Sekante, Rot = Tangente,
  Lavendel = f', Grün/Rot = steigend/fallend.
- Schriften: Inter (Oberfläche) und EB Garamond Light als Ersatz für die nicht freie
  Display-Schrift Waldenburg. Die Schriftdateien liegen nicht im Repo; sind sie installiert
  (z. B. in `~/Library/Fonts`), nutzen App, Plots und manimgx-Videos sie. Fehlt eine,
  greift der Fallback (Systemschrift bzw. Georgia, bei klassischem Manim Helvetica/Arial).
- Hell ist der Hauptmodus; Dunkel nutzt Tinten-Canvas `#0c0a09` mit Karten `#1c1917`.
- Kurze Einblendungen beim Seitenwechsel (`ANAKIT_ANIMATE=0` schaltet sie ab). Unter 1290 px
  Breite wird die Seitenleiste zum Auswahlfeld; Mindestbreite des Fensters 1280 px.
- Orbs in den Videos: `ANAKIT_NO_ORBS=1` lässt sie weg (rendert etwas schneller).

## Das Fenster

Ordner entpacken, dann im Terminal:

```bash
cd anakit                        # Ordnername ist egal
pip install -r requirements.txt  # einmalig
python3 app/anakit_qt.py
```

Neun Seiten: **Steigung & Tangente**, **Grenzwerte**, **Ableiten**,
**Kurvendiskussion** (mit der Aktion »Unterricht«), **Numerik** (SW5), **Höhere Ableitungen** (SW6),
**Optimierung** (SW7) **Integral** (SW8) und **Hauptsatz** (SW9). Jedes Ergebnis zeigt **Rechenweg**, **Zeichnung** und
**Animation**. Die Prüfung über Wolfram|Alpha gibt es auf jeder Seite.

Die Seiten Optimierung, Integral und Hauptsatz haben keine Animation
(Rechenweg und Zeichnung gibt es).

Die Zeichnungen (`plot_*`) sind matplotlib-Figuren, `dark=True` schaltet den
Dunkelmodus ein, `plotly_function` öffnet sie interaktiv. Die Animationen sind drei
Szenen: Sekante wird zur Tangente, Entstehung des Graphen von f′ und die
Kurvenanalyse (`anakit.grafik.anim`).

## Tests

```bash
python3 tests/tests_steigung.py     # ebenso limits, derivative, analysis, numerik,
python3 tests/tests_reihen.py       # reihen (auch kurve), exercises, plots, app
```
