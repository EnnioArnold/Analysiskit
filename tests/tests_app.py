#!/usr/bin/env python3
"""
Tests für anakit_qt (Fenster ohne Bildschirm): python3 tests/tests_app.py

Läuft mit QT_QPA_PLATFORM=offscreen, braucht kein Netz. Legt Bilder der
vier Seiten in tests/shots/ ab (oder dort, wo ANAKIT_SHOTS hinzeigt).
"""
import os, sys, time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'app'))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'pkg'))
import sympy as sp
import anakit_qt as A

SHOTS = os.environ.get("ANAKIT_SHOTS", os.path.join(HERE, "shots"))
os.makedirs(SHOTS, exist_ok=True)
N = {"ok": 0}


def check(cond, msg=""):
    assert cond, msg
    N["ok"] += 1


def raises_input(page, p, word=""):
    try:
        A.calc(page, p)
    except A.InputError as exc:
        check(word.lower() in str(exc).lower(), f"{p}: {exc}")
        return
    raise AssertionError(f"InputError erwartet: {p}")


# ---------------------------------------------------------------- Wolfram-Parser
check(sp.simplify(A.parse_wolfram_expr("3 x^2 - 3") - (3 * A.x**2 - 3)) == 0)
check(sp.simplify(A.parse_wolfram_expr("d/dx(x^3) = 3 x^2") - 3 * A.x**2) == 0)
check(sp.simplify(A.parse_wolfram_expr("y = 2 - x") - (2 - A.x)) == 0)
try:
    A.parse_wolfram_expr("(no result found)")
    check(False, "sollte werfen")
except ValueError:
    check(True)
check(A.parse_wolfram_limit("2") == ("value", 2))
check(A.parse_wolfram_limit("∞")[1] == sp.oo)
check(A.parse_wolfram_limit("-∞")[1] == -sp.oo)
check(A.parse_wolfram_limit("(limit does not exist)")[0] == "dne")
check(A.parse_wolfram_points("x = -1 and x = 1") == [-1.0, 1.0])
check(A.parse_wolfram_points("no critical points") == [])
ext = A.parse_wolfram_extrema("max{x^3 - 3 x} = 2 at x = -1\nmin{x^3 - 3 x} = -2 at x = 1")
check([(k, xv) for k, xv, _ in ext] == [("max", -1.0), ("min", 1.0)], ext)
check(A.exprs_equal(A.x**2 - 1, (A.x - 1) * (A.x + 1)) is True)
check(A.exprs_equal(A.x**2, A.x**3) is False)
check(A.values_equal(sp.sqrt(2), 1.41421356237))

# ---------------------------------------------------------------- Prüfläufe mit Attrappe
r = A.calc("derivative", {"f": "x^3", "action": "diff", "n": "1"})
rep = A.run_wolfram_checks("X", "derivative", {"f": "x^3", "action": "diff", "n": "1"}, r,
                           ask=lambda appid, q: "3 x^2")
check(rep.verdict == "ok", [(c.name, c.status) for c in rep.checks])
rep = A.run_wolfram_checks("X", "derivative", {"f": "x^3", "action": "diff", "n": "1"}, r,
                           ask=lambda appid, q: "2 x")
check(rep.verdict == "bad")
rep = A.run_wolfram_checks("X", "derivative", {"f": "x^3", "action": "diff", "n": "1"}, r,
                           ask=lambda appid, q: "Wolfram weiss es nicht")
check(rep.verdict != "bad" and any(c.status == "info" for c in rep.checks))


def offline(appid, q):
    raise RuntimeError("Kein Netz")


try:
    A.run_wolfram_checks("X", "derivative", {"f": "x^3", "action": "diff", "n": "1"}, r, ask=offline)
    check(False)
except RuntimeError:
    check(True)
r = A.calc("limits", {"f": "(x^2-1)/(x-1)", "action": "limit", "x0": "1", "side": "both"})
rep = A.run_wolfram_checks("X", "limits", {"f": "(x^2-1)/(x-1)", "action": "limit", "x0": "1",
                                           "side": "both"}, r, ask=lambda a, q: "2")
check(rep.verdict == "ok")
p = {"f": "x^3-3x", "action": "all", "a": "", "b": ""}
r = A.calc("curve", p)
answers = {"critical": "x = -1 and x = 1", "local extrema": "max{x^3 - 3 x} = 2 at x = -1\n"
           "min{x^3 - 3 x} = -2 at x = 1", "inflection": "x = 0"}


def curve_ask(appid, q):
    for k, v in answers.items():
        if q.startswith(k):
            return v
    raise RuntimeError(q)


rep = A.run_wolfram_checks("X", "curve", p, r, ask=curve_ask)
check(rep.verdict == "ok", [(c.name, c.status) for c in rep.checks])
r = A.calc("steigung", {"f": "x^2", "method": "tan", "x0": "1", "variant": "x"})
rep = A.run_wolfram_checks("X", "steigung", {"f": "x^2", "method": "tan", "x0": "1", "variant": "x"},
                           r, ask=lambda a, q: "2" if "derivative" in q else "y = 2 x - 1")
check(rep.verdict == "ok", [(c.name, c.status, c.theirs) for c in rep.checks])

# ---------------------------------------------------------------- Eingabefehler
raises_input("derivative", {"f": "x^^", "action": "diff", "n": "1"})
raises_input("derivative", {"f": "", "action": "diff", "n": "1"})
raises_input("limits", {"f": "1/0", "action": "limit", "x0": "1", "side": "both"})
raises_input("steigung", {"f": "x^2", "method": "sek12", "x1": "1", "x2": "1"}, "verschieden")
raises_input("limits", {"f": "x", "action": "limit", "x0": "abc", "side": "both"})
msg = A.friendly_error(ZeroDivisionError("x"))
check(isinstance(msg, str) and msg)

# ---------------------------------------------------------------- SW5/SW6: Seiten Numerik, Höhere Ableitungen
check(A.PAGE_KEYS == tuple(c.KEY for c in A.PAGE_CLASSES), "PAGE_KEYS und PAGE_CLASSES gleich")
p = dict(A.DEFAULTS["numerik"], action="newton", f="x^2-1.5", x0="3")
r = A.calc("numerik", p)
check(abs(r.root - 1.5 ** 0.5) < 1e-12, "Newton √1.5")
rep = A.run_wolfram_checks("X", "numerik", p, r, ask=lambda a, q: "x = -1.2247 or x = 1.2247")
check(rep.verdict == "ok", [(c.name, c.status) for c in rep.checks])
rep = A.run_wolfram_checks("X", "numerik", p, r, ask=lambda a, q: "x = 7")
check(rep.verdict == "bad", "falsche Nullstelle wird erkannt")
p = dict(A.DEFAULTS["numerik"], action="numdiff", f="x^3-5", x0="1", h="1e-6", kind="zentral")
r = A.calc("numerik", p)
check(abs(r.approx - 3) < 1e-9, "zentrale Differenz")
rep = A.run_wolfram_checks("X", "numerik", p, r, ask=lambda a, q: "3 x^2")
check(rep.verdict == "ok", [(c.name, c.status) for c in rep.checks])
raises_input("numerik", dict(A.DEFAULTS["numerik"], action="bisect", f="x^2+1", a="0", b="1"), "Vorzeichen")
raises_input("numerik", dict(A.DEFAULTS["numerik"], action="bisect", a="2", b="1"), "kleiner")
raises_input("numerik", dict(A.DEFAULTS["numerik"], action="newton", f="x^2-1", x0="0"), "waagrecht")
raises_input("numerik", dict(A.DEFAULTS["numerik"], action="numdiff", h="-1"), "mindestens")
p = dict(A.DEFAULTS["hoeher"], action="mac", f="e^x", n="4")
r = A.calc("hoeher", p)
check(sp.simplify(r.polynomial - sum(A.x**k / sp.factorial(k) for k in range(5))) == 0, "MacLaurin e^x")
rep = A.run_wolfram_checks("X", "hoeher", p, r,
                           ask=lambda a, q: "1 + x + x^2/2 + x^3/6 + x^4/24 + O(x^5)\n(Taylor series)")
check(rep.verdict == "ok", [(c.name, c.status) for c in rep.checks])
rep = A.run_wolfram_checks("X", "hoeher", p, r, ask=lambda a, q: "1 + x + O(x^5)")
check(rep.verdict == "bad", "falsches Polynom wird erkannt")
p = dict(A.DEFAULTS["hoeher"], action="higher", f="x^4", x0="0")
r = A.calc("hoeher", p)
check(r.kind == "relatives Minimum", "Sonderfall x^4")
rep = A.run_wolfram_checks("X", "hoeher", p, r, ask=lambda a, q: "x = 0")
check(rep.verdict == "ok", [(c.name, c.status) for c in rep.checks])
raises_input("hoeher", dict(A.DEFAULTS["hoeher"], action="mac", n="99"), "zwischen")
raises_input("hoeher", dict(A.DEFAULTS["hoeher"], action="taylor", f="ln(x)", x0="0", n="2"), "nicht definiert")

# ---------------------------------------------------------------- SW7/SW8: Seiten Optimierung, Integral
check(len(A.PAGE_CLASSES) == 13 and A.PAGE_KEYS[-4:] == ("substitution", "partiell", "anwendungen", "numint"), "dreizehn Seiten")
r = A.calc("optimierung", dict(A.DEFAULTS["optimierung"]))
check(sp.simplify(r.best - 2 * sp.Symbol("R", real=True, positive=True) / sp.sqrt(3)) == 0, "Zylinder: h = 2R/√3")
r = A.calc("optimierung", dict(A.EXAMPLES["optimierung"][1][1]))
check(sp.simplify(r.best - (2 - 2 * sp.sqrt(6) / 3)) == 0, "Holzstück: x₁")
raises_input("optimierung", dict(A.DEFAULTS["optimierung"], f=""), "Zielfunktion")
raises_input("optimierung", dict(A.DEFAULTS["optimierung"], b=""), "Bereich")
r = A.calc("integral", dict(A.DEFAULTS["integral"], action="limit"))
check(r.limit == sp.Rational(7, 3), "Integral: 7/3")
rep = A.run_wolfram_checks("X", "integral", dict(A.DEFAULTS["integral"], action="limit"), r, ask=lambda a, q: "7/3")
check(rep.verdict == "ok", [(c.name, c.status) for c in rep.checks])
raises_input("integral", dict(A.DEFAULTS["integral"], a="2", b="1"), "kleiner")
raises_input("integral", dict(A.DEFAULTS["integral"], n="0"), "zwischen")
raises_input("integral", dict(A.DEFAULTS["integral"], action="faulhaber", p="-1"), "Exponent")
# SW9: Seite Hauptsatz
p = dict(A.DEFAULTS["hauptsatz"], f="x^2", a="1", b="2", action="ftc")
r = A.calc("hauptsatz", p)
check(r.value == sp.Rational(7, 3), "Hauptsatz: 7/3")
rep = A.run_wolfram_checks("X", "hauptsatz", p, r, ask=lambda a, q: "7/3")
check(rep.verdict == "ok", [(c.name, c.status) for c in rep.checks])
rep = A.run_wolfram_checks("X", "hauptsatz", p, A.calc("hauptsatz", dict(p, action="anti")), ask=lambda a, q: "")
check(rep.checks and rep.checks[0].status == "info", "Stammfunktion: nur Hinweis")
r = A.calc("hauptsatz", dict(A.DEFAULTS["hauptsatz"], f="2x", a="0", a2="1", action="area"))
check(r.difference == 1, "Flächenfunktion: F₁ − F₂ = 1")
raises_input("hauptsatz", dict(A.DEFAULTS["hauptsatz"], a="2", b="1"), "kleiner")
raises_input("hauptsatz", dict(A.DEFAULTS["hauptsatz"], f="1/x", a="-1", b="1"), "stetig")
raises_input("hauptsatz", dict(A.DEFAULTS["hauptsatz"], a=""), "untere Grenze")
r = A.calc("curve", dict(A.DEFAULTS["curve"], f="-1/6*x^4+2/3*x^3+2", action="sketch"))
check(r.saddles == [(0, 2)] and r.maxima == [(3, sp.Rational(13, 2))], "Kurvendiskussion wie im Unterricht")
raises_input("curve", dict(A.DEFAULTS["curve"], action="sketch", a="0", b="1"), "ℝ")

# ---------------------------------------------------------------- Rechnen ohne Fenster
for key, examples in A.EXAMPLES.items():
    for name, params in examples:
        q = dict(A.DEFAULTS[key]); q.update(params)
        res = A.calc(key, q)
        vm = A.build_vm(res, False)
        check(vm.steps or vm.highlights, (key, name))
        check(A.build_vm(res, True) is not None)
        check(isinstance(res.latex(), str))

# ---------------------------------------------------------------- Fenster
app, win = A.create_app([])
win.show()
app.processEvents()
for i, page in enumerate(win.pages):
    win.set_page(i)
    page.load_example(A.EXAMPLES[page.KEY][0][0])
    page.wait()
    check(page.result is not None and page.vm is not None, page.KEY)
    for view, tab in ((0, "rechenweg"), (1, "zeichnung"), (2, "animation")):
        A.show_view(page, view)
        page.wait()
        for _ in range(10):
            app.processEvents()
        win.grab().save(os.path.join(SHOTS, f"app_{page.KEY}_{tab}.png"))
    A.show_view(page, 0)
    check(page.plot.figure is not None, f"{page.KEY}: keine Zeichnung")

# Fehlerkarte statt Absturz
page = win.pages[2]
win.set_page(2)
page.p["f"] = "x^^"
page.sync_widgets()
page.compute(); page.wait()
check(page.result is None)
app.processEvents()
win.grab().save(os.path.join(SHOTS, "app_fehler.png"))

# Verlauf, Export, Dezimal, Thema
page = win.pages[0]
win.set_page(0)
for name, _ in A.EXAMPLES["steigung"][:12]:
    page.load_example(name); page.wait()
check(len(page.history) <= A.HISTORY_LIMIT)
page.copy_latex()
check(A.QGuiApplication.clipboard().text() == page.result.latex())
win.set_theme(1); app.processEvents()
page.wait()
win.grab().save(os.path.join(SHOTS, "app_steigung_dunkel.png"))
win.set_theme(0)

# Wolfram-Bereich offline (Attrappe statt Netz)
panel = page.wolfram
panel.build_checks = lambda appid: (lambda: A.run_wolfram_checks(
    appid, page.KEY, dict(page.result_p), page.result, ask=offline))
A.load_appid = lambda: "TEST"
panel.start(); panel.wait(20000)
check(panel.report is None and panel.status and panel.status[0] == "bad", panel.status)
panel.build_checks = lambda appid: (lambda: A.run_wolfram_checks(
    appid, page.KEY, dict(page.result_p), page.result, ask=lambda a, q: "y = 2 x - 1"))
panel.start(); panel.wait(20000)
check(panel.report is not None, (panel.status, page.result_p))
win.grab().save(os.path.join(SHOTS, "app_wolfram.png"))

# Animation: ohne Manim sagt die Karte, warum nichts geht, und stürzt nicht ab
ok, why = A.anim_state()
check(isinstance(ok, bool))
job = A.anim_job_for("steigung", {"f": "x^2", "method": "tan", "x0": "1"}, object(),
                     "secant_to_tangent", "medium") if A.ak_anim else None
check(job is None or hasattr(job, "scene") or isinstance(job, str))
if A.ak_anim:
    bp = dict(A.DEFAULTS["numerik"], action="bisect", f="x^2-1.5", a="1", b="4")
    job = A.anim_job_for("numerik", bp, object(), "bisection", "low")
    check(getattr(job, "scene", "") == "bisection" and (job.a, job.b) == (1.0, 4.0), job)
    check(isinstance(A.anim_job_for("numerik", dict(bp, action="newton"), object(), "bisection", "low"), str))
    check(isinstance(A.anim_job_for("hoeher", bp, object(), "bisection", "low"), str))
    check(isinstance(A.anim_job_for("numerik", dict(bp, f="x^2+1"), object(), "bisection", "low"), str))
    from types import SimpleNamespace as NS
    jn = A.anim_job_for("numerik", {"f": "x^2-2", "action": "newton", "x0": "3"},
                        NS(rows=[0, 1, 2, 3]), "newton", "low")
    check(getattr(jn, "scene", "") == "newton" and jn.n == 4 and jn.x0 == 3.0, jn)
    check(isinstance(A.anim_job_for("hoeher", {"f": "x^2"}, object(), "newton", "low"), str))
if A.ak_anim:
    ph = dict(A.DEFAULTS["hoeher"], action="taylor", f="exp(x)", x0="1", n="3")
    job = A.anim_job_for("hoeher", ph, object(), "taylor", "low")
    check(getattr(job, "scene", "") == "taylor" and job.n == 3 and job.x0 == 1.0, job)
    job = A.anim_job_for("hoeher", dict(ph, action="higher"), object(), "taylor", "low")
    check(isinstance(job, str), job)
check(A.ANIM_SCENES["numerik"] == {"Bisektion": "bisection", "Newton-Verfahren": "newton",
                                   "Differenzenquotient": "numdiff", "Fehler und Schrittweite": "diff_error"})
check(A.ANIM_SCENES["hoeher"] == {"Taylor-Polynome": "taylor", "Kurvenüberblick": "curve_analysis"})
for _page in ("optimierung", "hauptsatz", "substitution", "partiell", "anwendungen"):
    check(_page in A.ANIM_SCENES, _page)

# Zeichnung: Mausrad zoomt, Doppelklick setzt zurück, Hover zeigt Koordinaten
import matplotlib.pyplot as plt
from types import SimpleNamespace as NS
pc = A.PlotCanvas()
fig, ax_ = plt.subplots()
xs_ = [i / 10 for i in range(-50, 51)]
ax_.plot(xs_, [x * x for x in xs_])
pc.show_figure(fig)
xl0 = ax_.get_xlim()
pc._on_scroll(NS(inaxes=ax_, xdata=0.0, ydata=0.0, step=1))
check(ax_.get_xlim()[1] - ax_.get_xlim()[0] < xl0[1] - xl0[0], "Zoom")
pc._on_press(NS(inaxes=ax_, button=1, dblclick=True, x=0, y=0))
check(tuple(ax_.get_xlim()) == tuple(xl0), "Reset")
pc._on_move(NS(inaxes=ax_, xdata=2.0, ydata=0.0, x=0, y=0))
check("Kurve: 4.000" in pc.readout.text(), pc.readout.text())
pc.clear()

# Einstellungen: Dialog speichert in QSettings (danach zurückgesetzt, echte Werte bleiben unberührt)
from PySide6.QtCore import QSettings
_ein = QSettings("anakit", "app")
_alt = {k: _ein.value(k) for k in ("dezimal", "anim_qualitaet", "anim_auto", "dunkel")}
try:
    dlg = A.EinstellungenDialog(win)
    dlg.seg_fmt.set_value(1)
    dlg.cb_auto_anim.setChecked(True)
    dlg.drop_q.set_value("Scharf")
    dlg._save()
    check(A.einstellung("dezimal", False, bool) is True and A.einstellung("anim_auto", False, bool) is True)
    check(A.einstellung("anim_qualitaet", "Normal") == "Scharf")
    dlg._zuruecksetzen()
    check(A.einstellung("dezimal", False, bool) is False)
finally:
    for k, v in _alt.items():
        _ein.remove(k) if v is None else _ein.setValue(k, v)
check("Einstellungen" in [b.text() for b in win.sidebar.findChildren(A.QPushButton)])

win.close()
# Mathe-Tastatur: fügt in das Funktionsfeld ein, Cursor landet in der Klammer
page = win.pages[-1]
was = page.keyboard.isHidden()
page.toggle_keyboard()
check(all(pg.keyboard.isHidden() != was for pg in win.pages), "Tastatur auf allen Seiten umgeschaltet")
page.f_edit.setText("")
page.keyboard.press("sqrt()", 1)
page.f_edit.insert("x")
check(page.f_edit.text() == "sqrt(x)", "Tastatur: sqrt(x)")
page.keyboard.press("^2", 0)
check(page.f_edit.text() == "sqrt(x^2)", "Tastatur: ^2 an der Cursorstelle")
from anakit.core import parse as _kp
check(all(_kp(t.replace("()", "(x)").replace("(,)", "(x,2)")) is not None
          for row in A.MATH_KEYS for _, t, _ in row if t not in ("(", ")", "*", "^2", "^()", "()/()", "-oo")),
      "Tastatur: Texte lesbar")
page.toggle_keyboard()

print(f"tests_app: {N['ok']} Prüfungen ok. Bilder in {SHOTS}")
