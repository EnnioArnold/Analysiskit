"""
Szenen zum Differenzieren, deren Daten aus dem Ergebnis der Seite kommen (job.extra):

optimum          SW7  Zielfunktion Z auf dem Bereich, Z′ = 0 und das Optimum
numdiff          SW5  Differenzenquotient (vorwärts, rückwärts, zentral) mit kleiner werdendem h
diff_error       SW5  Fehler der Differenz über h = 10⁻ᵏ: erst Verfahrens-, dann Rundungsfehler
line_two_points  SW1  Gerade durch zwei Punkte: Steigungsdreieck und Geradengleichung
"""

from __future__ import annotations

from .anim_hilfe import PANEL_X, fit, frame_for, panel, vline

KIND_TEXT = {"vorwaerts": "vorwärts", "rueckwaerts": "rückwärts", "zentral": "zentral"}


def secant_points(kind: str, x0: float, h: float) -> tuple[float, float]:
    """Die beiden Stellen des Differenzenquotienten."""
    return {"vorwaerts": (x0, x0 + h), "rueckwaerts": (x0 - h, x0),
            "zentral": (x0 - h, x0 + h)}[kind]


def shrinking_h(span: float, h_end: float, count: int = 4) -> list[float]:
    """Gut sichtbare h (ein Drittel des Ausschnitts, dann halbieren), zuletzt das h der Rechnung."""
    hs = [span / 3 / 2 ** i for i in range(count)]
    if h_end and h_end < hs[-1]:
        hs.append(h_end)
    return hs


def make_all(c):
    np, _num = c.np, c._num

    class OptimumScene(c.AnaScene):
        """Z(var) über dem Bereich, ein Punkt sucht das Optimum, dort ist die Tangente waagrecht."""

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            lo, hi = self.xlim
            var, best, value = ex["var"], float(ex["best"]), float(ex["value"])
            goal = "Maximum" if str(ex["goal"]).lower().startswith("max") else "Minimum"
            fr, scan = frame_for(c, self, fn, lo, hi, include=[value])
            title = self.headline(job.title or f"Optimierung: {goal} von Z({var})")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            graph, _ = self.graph(fr, fn, th.accent, scan)
            rows = [(f"Z({var}) = {ex['label']}", 24, th.text),
                    (f"Bereich: {_num(lo, 3)} … {_num(hi, 3)}", 22, th.muted)]
            if ex["params"]:
                rows.append((f"gezeichnet mit {ex['params']}", 22, th.muted))
            info = panel(c, self, rows)
            self.play(c.Create(graph), c.FadeIn(info), run_time=2.0)
            self.say(f"Zielfunktion nach der Elimination: nur noch {var} ist frei.", wait=0.6)

            t = c.ValueTracker(lo + 0.02 * (hi - lo))

            def y_at(x):
                return self.safe(fn, x, 0.0)

            dot = c.always_redraw(lambda: self.dot(fr.p(t.get_value(), y_at(t.get_value())),
                                                   th.tangent, 0.11))
            read = c.always_redraw(lambda: self.T(
                f"{var} = {_num(t.get_value(), 3)}    Z = {_num(y_at(t.get_value()), 4)}",
                24, th.tangent).move_to(c.RIGHT * PANEL_X + c.DOWN * 0.3))
            self.play(c.FadeIn(dot), c.FadeIn(read), run_time=0.6)
            self.say(f"Wir fahren {var} durch den Bereich und lesen Z ab …", wait=0.2)
            self.play(t.animate.set_value(hi - 0.02 * (hi - lo)), run_time=3.0, rate_func=c.smooth)
            self.play(t.animate.set_value(best), run_time=2.2, rate_func=c.smooth)
            for m in (dot, read):
                m.clear_updaters()

            tangent = fr.line(best, value, 0.0, th.tangent, 5,
                              xrange=(best - 0.18 * (hi - lo), best + 0.18 * (hi - lo)))
            guide = c.VGroup(vline(c, fr, best, value, th.muted))
            self.play(c.Create(tangent), c.FadeIn(guide), run_time=1.2)
            self.say(f"Am {goal} ist die Tangente waagrecht: Z′({var}) = 0.", wait=0.8)
            res = panel(c, self, [(f"{var}* = {_num(best, 4)}", 28, th.hi),
                                  (f"Z({var}*) = {_num(value, 4)}", 28, th.hi)], top=-0.9)
            self.play(c.FadeOut(read), c.Write(res), run_time=1.2)
            self.play(c.Indicate(dot, color=th.hi), run_time=1.0)
            self.say(f"{goal} bei {var} = {_num(best, 4)} mit Z = {_num(value, 4)}.", 24, th.good,
                     wait=1.0)
            self.wait(1.2)

    class NumDiffScene(c.AnaScene):
        """Sekanten des Differenzenquotienten werden mit h kleiner zur Tangente."""

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            lo, hi = self.xlim
            x0, kind = float(job.x0), ex["kind"]
            exact = None if ex["exact"] is None else float(ex["exact"])
            y0 = self.safe(fn, x0, 0.0)
            fr, scan = frame_for(c, self, fn, lo, hi, include=[y0])
            title = self.headline(job.title or f"Numerisch differenzieren ({KIND_TEXT[kind]})")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            graph, _ = self.graph(fr, fn, th.accent, scan)
            p0 = self.dot(fr.p(x0, y0), th.text, 0.1)
            self.play(c.Create(graph), c.FadeIn(p0), run_time=1.8)
            formula = {"vorwaerts": "D = (f(x₀+h) − f(x₀)) / h",
                       "rueckwaerts": "D = (f(x₀) − f(x₀−h)) / h",
                       "zentral": "D = (f(x₀+h) − f(x₀−h)) / (2h)"}[kind]
            head = panel(c, self, [(formula, 24, th.text)], top=2.4)
            self.play(c.FadeIn(head), run_time=0.8)
            self.say("Statt der Tangente: Steigung einer Sekante mit kleinem h.", wait=0.5)

            def quotient(h):
                xa, xb = secant_points(kind, x0, h)
                return (self.safe(fn, xb, np.nan) - self.safe(fn, xa, np.nan)) / (xb - xa)

            rows = c.VGroup()
            cur = None
            for h in shrinking_h(hi - lo, float(ex["h"])):
                xa, xb = secant_points(kind, x0, h)
                d = quotient(h)
                ya = self.safe(fn, xa, y0)
                sec = c.VGroup(fr.line(xa, ya, d, th.secant, 4),
                               self.dot(fr.p(xa, ya), th.secant, 0.08),
                               self.dot(fr.p(xb, self.safe(fn, xb, y0)), th.secant, 0.08))
                err = "" if exact is None else f"   Fehler {_num(abs(d - exact), 3) if abs(d - exact) >= 1e-3 else f'{abs(d - exact):.1e}'}"
                row = self.T(f"h = {_num(h, 4) if h >= 1e-3 else f'{h:.0e}'}   D = {_num(d, 6)}{err}",
                             21, th.secant)
                rows.add(fit(c, row))
                rows.arrange(c.DOWN, aligned_edge=c.LEFT, buff=0.18)
                rows.move_to(c.RIGHT * PANEL_X + c.UP * 1.7, aligned_edge=c.UP)
                fit(c, rows)
                if cur is None:
                    self.play(c.Create(sec), c.FadeIn(row), run_time=1.2)
                else:
                    self.play(c.ReplacementTransform(cur, sec), c.FadeIn(row), run_time=1.2)
                cur = sec
                self.wait(0.4)
            if exact is not None:
                tan = fr.line(x0, y0, exact, th.tangent, 5)
                self.play(c.Create(tan), run_time=1.0)
                done = self.T(f"exakt: f′(x₀) = {_num(exact, 6)}", 24, th.tangent)
                done.next_to(rows, c.DOWN, aligned_edge=c.LEFT, buff=0.35)
                self.play(c.Write(done), run_time=0.8)
                order = "h²" if kind == "zentral" else "h"
                self.say(f"Der Fehler schrumpft wie {order}: die Sekante legt sich an die Tangente.",
                         24, th.good, wait=1.0)
            else:
                self.say("Die Sekanten nähern sich der Tangente an.", 24, th.good, wait=1.0)
            self.wait(1.2)

    class DiffErrorScene(c.AnaScene):
        """Fehler über k (h = 10⁻ᵏ), logarithmisch: das Minimum ist die beste Schrittweite."""

        def construct(self):
            th, job, ex = self.th, self.job, self.job.extra
            rows = [(float(h), float(e)) for h, _, e in ex["rows"]]
            ks = [-np.log10(h) for h, _ in rows]
            es = [np.log10(max(e, 1e-17)) for _, e in rows]
            ylim = (min(es) - 0.8, max(es) + 0.8)
            fr = c.Frame((min(ks) - 0.5, max(ks) + 0.5), ylim, 8.2, 5.0, (-2.45, -0.25), font=self.font)
            title = self.headline(job.title or f"Fehler der Differenz ({KIND_TEXT[ex['kind']]})")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            axes_info = panel(c, self, [("waagrecht: k mit h = 10⁻ᵏ", 22, th.muted),
                                        ("senkrecht: log₁₀ des Fehlers", 22, th.muted)], top=2.5)
            self.play(c.FadeIn(axes_info), run_time=0.6)
            self.say("Für jedes h = 10⁻ᵏ: Abstand der Näherung zum exakten Wert.", wait=0.4)
            best = int(np.argmin(es))
            prev = None
            for i, (k, e) in enumerate(zip(ks, es)):
                col = th.good if i <= best else th.bad
                d = self.dot(fr.p(k, e), col, 0.08)
                anims = [c.FadeIn(d)]
                if prev is not None:
                    anims.append(c.Create(c.Line(fr.p(*prev), fr.p(k, e), color=col, stroke_width=3)))
                self.play(*anims, run_time=0.35)
                prev = (k, e)
                if i == min(best, len(ks) - 1) and i:
                    self.say("Erst sinkt der Fehler: der Verfahrensfehler wird kleiner.", wait=0.3)
            self.say("Dann steigt er wieder: Rundungsfehler, weil fast gleiche Zahlen "
                     "voneinander abgezogen werden.", 23, wait=0.6)
            ring = c.Circle(radius=0.2, color=th.hi, stroke_width=4).move_to(fr.p(ks[best], es[best]))
            res = panel(c, self, [(f"beste Schrittweite h = 1e-{round(ks[best])}", 26, th.hi),
                                  (f"Fehler ≈ {10 ** es[best]:.1e}", 24, th.hi)], top=0.6)
            self.play(c.Create(ring), c.Write(res), run_time=1.2)
            self.say("Das Minimum der Kurve ist die optimale Schrittweite.", 24, th.good, wait=1.0)
            self.wait(1.2)

    class LineTwoPointsScene(c.AnaScene):
        """Zwei Punkte, Steigungsdreieck Δy/Δx, dann die ganze Gerade."""

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            (x1, y1), (x2, y2) = (map(float, ex["p1"]), map(float, ex["p2"]))
            lo, hi = self.xlim
            fr, _ = frame_for(c, self, fn, lo, hi, include=[y1, y2])
            title = self.headline(job.title or "Gerade durch zwei Punkte")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            P1, P2 = fr.p(x1, y1), fr.p(x2, y2)
            dots = c.VGroup(self.dot(P1, th.text), self.dot(P2, th.text),
                            self.T("P₁", 24).next_to(P1, c.UP + c.LEFT, buff=0.1),
                            self.T("P₂", 24).next_to(P2, c.RIGHT + (c.DOWN if y2 < y1 else c.UP), buff=0.1))
            self.play(c.FadeIn(dots), run_time=0.8)
            if x1 == x2:
                line = c.Line(fr.p(x1, fr.ylim[0]), fr.p(x1, fr.ylim[1]), color=th.accent, stroke_width=5)
                self.play(c.Create(line), run_time=1.2)
                self.say(f"Senkrechte Gerade x = {_num(x1, 3)}: keine Steigung.", 24, th.good, wait=1.0)
                self.wait(1.0)
                return
            m = (y2 - y1) / (x2 - x1)
            corner = fr.p(x2, y1)
            tri = c.VGroup(c.DashedLine(P1, corner, dash_length=0.1, color=th.tangent, stroke_width=3),
                           c.DashedLine(corner, P2, dash_length=0.1, color=th.tangent, stroke_width=3),
                           self.T(f"Δx = {_num(x2 - x1, 3)}", 22, th.tangent).next_to(
                               (P1 + corner) / 2, c.DOWN if y2 >= y1 else c.UP, buff=0.12),
                           self.T(f"Δy = {_num(y2 - y1, 3)}", 22, th.tangent).next_to(
                               (corner + P2) / 2, c.RIGHT if x2 >= x1 else c.LEFT, buff=0.12))
            self.play(c.Create(tri), run_time=1.2)
            self.say("Steigung m = Δy / Δx", wait=0.4)
            q = y1 - m * x1
            info = panel(c, self, [(f"m = {_num(y2 - y1, 3)} / {_num(x2 - x1, 3)} = {_num(m, 4)}", 24,
                                    th.tangent),
                                   (f"q = y₁ − m·x₁ = {_num(q, 4)}", 24, th.text)])
            self.play(c.Write(info), run_time=1.0)
            line = fr.line(x1, y1, m, th.accent, 5)
            self.play(c.Create(line), run_time=1.4)
            eq = self.T(f"y = {_num(m, 4)} x {'+' if q >= 0 else '−'} {_num(abs(q), 4)}", 28, th.hi)
            eq.next_to(info, c.DOWN, aligned_edge=c.LEFT, buff=0.4)
            self.play(c.Write(eq), run_time=1.0)
            self.say("Die Gerade geht durch beide Punkte.", 24, th.good, wait=1.0)
            self.wait(1.0)

    return {"optimum": OptimumScene, "numdiff": NumDiffScene, "diff_error": DiffErrorScene,
            "line_two_points": LineTwoPointsScene}
