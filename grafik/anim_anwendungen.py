"""
Szenen zu den Anwendungen der Integralrechnung (SW11, SW12); Daten aus dem Ergebnis (job.extra):

area_between  Fläche zwischen f und g, Stück für Stück zwischen den Schnittstellen
improper      Uneigentliches Integral: die Grenze läuft gegen ∞ bzw. gegen die Polstelle
volume        Rotationskörper aus Scheiben (Drehung um die x- oder die y-Achse)
arc_length    Bogenlänge als Grenzwert von Sehnenzügen
surface       Mantelfläche aus schmalen Bändern (Kegelstümpfen)
"""

from __future__ import annotations

from .anim_hilfe import PANEL_X, fit, frame_for, panel, region, vline
from .anim_integralrechnung import cumulative


def chord_length(xs, ys) -> float:
    import numpy as np
    return float(np.hypot(np.diff(xs), np.diff(ys)).sum())


def make_all(c):
    np, _num, _Fn = c.np, c._num, c._Fn
    Ellipse = c.mod.Ellipse

    class AreaBetweenScene(c.AnaScene):
        """f und g, die Teilflächen zwischen den Schnittstellen, Beträge addiert."""

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            G = _Fn(ex["g"])
            lo, hi = self.xlim
            gv = G(np.linspace(lo, hi, 60))
            fr, scan = frame_for(c, self, fn, lo, hi, include=[float(v) for v in gv[np.isfinite(gv)]])
            title = self.headline(job.title or "Fläche zwischen zwei Kurven")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            gf, _ = self.graph(fr, fn, th.accent, scan)
            gg, _ = self.graph(fr, G, th.tangent)
            info = panel(c, self, [(f"f(x) = {ex['label_f']}", 24, th.accent),
                                   (f"g(x) = {ex['label_g']}", 24, th.tangent)], top=2.5)
            self.play(c.Create(gf), c.Create(gg), c.FadeIn(info), run_time=1.8)
            pts = sorted({p for lo_, hi_, _, _ in ex["pieces"] for p in (lo_, hi_)})
            cuts = c.VGroup(*(self.dot(fr.p(x, self.safe(fn, x, 0.0)), th.hi, 0.08) for x in pts))
            self.play(c.FadeIn(cuts), run_time=0.8)
            self.say("Schnittstellen von f und g teilen die Fläche in Stücke.", wait=0.5)
            rows = c.VGroup()
            for k, (p0, p1, pos, val) in enumerate(ex["pieces"]):
                xs = np.linspace(p0, p1, 240)
                col = th.good if pos else th.bad
                r = region(c, fr, xs, np.maximum(fn(xs), G(xs)), np.minimum(fn(xs), G(xs)), col, 0.4)
                row = self.T(f"∫ von {_num(p0, 3)} bis {_num(p1, 3)} (f − g) dx = {_num(val, 4)}", 21, col)
                rows.add(fit(c, row))
                rows.arrange(c.DOWN, aligned_edge=c.LEFT, buff=0.2)
                fit(c, rows.next_to(info, c.DOWN, aligned_edge=c.LEFT, buff=0.45))
                self.play(c.FadeIn(r), c.FadeIn(row), run_time=1.0)
                if k == 0:
                    self.say("Wo g über f liegt, ist f − g negativ: dort zählt der Betrag.", wait=0.4)
            tot = self.T(f"A = Σ |…| = {_num(float(ex['area']), 4)}", 28, th.hi)
            tot.next_to(rows, c.DOWN, aligned_edge=c.LEFT, buff=0.4)
            self.play(c.Write(tot), run_time=1.0)
            self.say("Die Fläche ist die Summe der Beträge der Teilintegrale.", 24, th.good, wait=1.2)
            self.wait(1.0)

    class ImproperScene(c.AnaScene):
        """Die bewegliche Grenze läuft gegen ∞ oder gegen die Polstelle; I(R) strebt gegen den Wert."""

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            lo, hi = self.xlim
            fr, scan = frame_for(c, self, fn, lo, hi)
            title = self.headline(job.title or "Uneigentliches Integral")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            g, _ = self.graph(fr, fn, th.accent, scan)
            info = panel(c, self, [(f"f(x) = {ex['label_f']}", 24, th.text), (ex["label"], 24, th.text)], top=2.5)
            self.play(c.Create(g), c.FadeIn(info), run_time=1.8)
            self.say("Statt einzusetzen: eine bewegliche Grenze, dann der Grenzwert.", wait=0.5)
            below = info
            for st in ex["steps"]:
                fixed, Rs, Is = float(st["fixed"]), [float(r) for r in st["R"]], [float(v) for v in st["I"]]
                head = self.T(st["name"], 22, th.muted).next_to(below, c.DOWN, aligned_edge=c.LEFT, buff=0.4)
                self.play(c.FadeIn(head), run_time=0.5)
                cur = None
                for R, I in zip(Rs, Is):
                    x0, x1 = sorted((fixed, min(max(R, lo), hi)))
                    xs = np.linspace(x0, x1, 300)
                    shade = region(c, fr, xs, fn(xs), None, th.good, 0.4)
                    mark = vline(c, fr, min(max(R, lo), hi), self.safe(fn, min(max(R, lo), hi), 0.0), th.hi)
                    row = self.T(f"{st['var']} = {_num(R, 4)}:   I = {_num(I, 5)}", 22, th.good)
                    fit(c, row.next_to(head, c.DOWN, aligned_edge=c.LEFT, buff=0.2))
                    new = c.VGroup(shade, mark, row)
                    if cur is None:
                        self.play(c.FadeIn(new), run_time=0.9)
                    else:
                        self.play(c.ReplacementTransform(cur, new), run_time=0.9)
                    cur = new
                    self.wait(0.25)
                lim = st["lim"]
                end = self.T(f"Grenzwert: {lim}", 24, th.hi).next_to(cur[2], c.DOWN, aligned_edge=c.LEFT,
                                                                     buff=0.25)
                self.play(c.Write(end), run_time=0.8)
                below = end
                self.play(c.FadeOut(cur[0]), c.FadeOut(cur[1]), run_time=0.5)
            value = ex["value"]
            if value is None:
                self.say("Der Grenzwert existiert nicht: das Integral divergiert.", 24, th.bad, wait=1.2)
            else:
                self.say(f"Wert des uneigentlichen Integrals: {value}", 24, th.good, wait=1.2)
            self.wait(1.0)

    def _running(job, ex, xs):
        """Wachsender Wert der Rotations-/Längenformel entlang xs, skaliert auf das exakte Ergebnis."""
        integrand = _Fn(ex["integrand"])
        _, acc = cumulative(integrand, xs[0], xs[-1], len(xs) - 1)
        total = float(ex["value"])
        return acc / acc[-1] * total if abs(acc[-1]) > 1e-12 else acc

    class _RotationScene(c.AnaScene):
        """Gemeinsamer Aufbau von Volumen und Mantelfläche: Profil, Spiegelbild, Scheiben bzw. Bänder."""

        WHAT = "V"
        TITLE = "Rotationskörper"

        def setup_frame(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            a, b = float(job.a), float(job.b)
            xs = np.linspace(a, b, 400)
            ys = np.nan_to_num(fn(xs))
            axis = ex["axis"]
            if axis == "x":
                M = float(np.abs(ys).max()) * 1.15 or 1.0
                pad = 0.12 * (b - a)
                fr = c.Frame((a - pad, b + pad), (-M, M), 8.2, 5.0, (-2.45, -0.25), font=self.font)
                prof = (xs, ys)
                mirror = (xs, -ys)
            else:
                X = float(np.abs(xs).max()) * 1.15 or 1.0
                lo_y, hi_y = float(ys.min()), float(ys.max())
                pad = 0.12 * (hi_y - lo_y or 1.0)
                fr = c.Frame((-X, X), (min(0.0, lo_y) - pad, hi_y + pad), 8.2, 5.0, (-2.45, -0.25),
                             font=self.font)
                prof = (xs, ys)
                mirror = (-xs, ys)
            return fr, xs, ys, prof, mirror, axis

        def ring(self, fr, axis, x, y, color, fill=0.0, width=3):
            """Eine Scheibe (bzw. ein Rand) im Schrägbild: Ellipse quer zur Drehachse."""
            if axis == "x":
                r = abs(fr.p(x, y)[1] - fr.p(x, 0)[1])
                e = Ellipse(width=max(0.3 * r, 0.02), height=max(2 * r, 0.02), color=color, stroke_width=width)
                e.move_to(fr.p(x, 0))
            else:
                r = abs(fr.p(x, y)[0] - fr.p(0, y)[0])
                e = Ellipse(width=max(2 * r, 0.02), height=max(0.3 * r, 0.02), color=color, stroke_width=width)
                e.move_to(fr.p(0, y))
            if fill:
                e.set_fill(color, opacity=fill)
            return e

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            fr, xs, ys, prof, mirror, axis = self.setup_frame()
            title = self.headline(job.title or self.TITLE)
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            p1 = c.VMobject(color=th.accent, stroke_width=5)
            p1.set_points_as_corners(fr.pts(*prof))
            p2 = c.VMobject(color=th.muted, stroke_width=3)
            p2.set_points_as_corners(fr.pts(*mirror))
            axis_line = (c.Line(fr.p(fr.xlim[0], 0), fr.p(fr.xlim[1], 0), color=th.hi, stroke_width=3)
                         if axis == "x" else
                         c.Line(fr.p(0, fr.ylim[0]), fr.p(0, fr.ylim[1]), color=th.hi, stroke_width=3))
            info = panel(c, self, [(f"f(x) = {ex['label']}", 24, th.text),
                                   (f"Drehung um die {axis}-Achse", 22, th.hi),
                                   (ex["formula"], 24, th.tangent)], top=2.5)
            self.play(c.Create(p1), c.Create(axis_line), c.FadeIn(info), run_time=1.6)
            self.say(f"Das Profil f dreht sich um die {axis}-Achse.", wait=0.3)
            self.play(c.mod.TransformFromCopy(p1, p2), run_time=1.4)
            run = _running(job, ex, xs)
            q = c.ValueTracker(0.0)

            def idx():
                return int(round(q.get_value() * (len(xs) - 1)))

            def disc():
                i = idx()
                return self.ring(fr, axis, xs[i], ys[i], th.good, fill=0.25 if self.WHAT == "V" else 0.0,
                                 width=4)

            def read():
                m = self.T(f"{self.WHAT} bis x = {_num(xs[idx()], 3)}:  {_num(run[idx()], 4)}", 23,
                              th.good).move_to(c.RIGHT * PANEL_X + c.DOWN * 0.3)
                return fit(c, m)

            d, r = c.always_redraw(disc), c.always_redraw(read)
            self.add(d, r)
            self.say(self.SWEEP, wait=0.2)
            self.play(q.animate.set_value(1.0), run_time=4.5, rate_func=c.linear)
            for m in (d, r):
                m.clear_updaters()
            body = c.VGroup(*(self.ring(fr, axis, xs[i], ys[i], th.secant, width=2)
                              for i in np.linspace(0, len(xs) - 1, 13).astype(int)))
            self.play(c.FadeOut(d), c.FadeIn(body), run_time=1.2)
            res = self.T(f"{self.WHAT} = {ex['exact']}", 28, th.hi)
            fit(c, res.next_to(r, c.DOWN, aligned_edge=c.LEFT, buff=0.35))
            self.play(c.Write(res), run_time=1.0)
            self.say(self.DONE, 24, th.good, wait=1.2)
            self.wait(1.0)

    class VolumeScene(_RotationScene):
        WHAT = "V"
        TITLE = "Volumen eines Rotationskörpers"
        SWEEP = "Kreisscheiben wandern durch den Körper und summieren sich zum Volumen."
        DONE = "Summe unendlich dünner Kreisscheiben: V = π ∫ r² dx."

    class SurfaceScene(_RotationScene):
        WHAT = "M"
        TITLE = "Mantelfläche eines Rotationskörpers"
        SWEEP = "Schmale Bänder (Kegelstümpfe) summieren sich zur Mantelfläche."
        DONE = "Band um Band: M = 2π ∫ r · √(1 + f′²) dx."

    class ArcLengthScene(c.AnaScene):
        """Sehnenzüge mit 1, 2, 4, … Stücken; ihre Länge strebt gegen die Bogenlänge."""

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            a, b = float(job.a), float(job.b)
            lo, hi = self.xlim
            fr, scan = frame_for(c, self, fn, lo, hi)
            title = self.headline(job.title or "Bogenlänge")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            g, _ = self.graph(fr, fn, th.accent, scan)
            info = panel(c, self, [(f"f(x) = {ex['label']}", 24, th.text),
                                   ("s = ∫ₐᵇ √(1 + f′(x)²) dx", 24, th.tangent)], top=2.5)
            self.play(c.Create(g), c.FadeIn(info), run_time=1.6)
            self.say("Wir ersetzen den Bogen durch gerade Sehnen.", wait=0.3)
            cur = None
            for n in (1, 2, 4, 8, 16, 32):
                xs = np.linspace(a, b, n + 1)
                ys = fn(xs)
                poly = c.VMobject(color=th.tangent, stroke_width=4)
                poly.set_points_as_corners(fr.pts(xs, np.clip(ys, *fr.ylim)))
                dots = c.VGroup(*(self.dot(fr.p(x, y), th.tangent, 0.05) for x, y in zip(xs, ys))) \
                    if n <= 16 else c.VGroup()
                row = self.T(f"n = {n}:  Länge = {_num(chord_length(xs, ys), 5)}", 23, th.tangent)
                fit(c, row.next_to(info, c.DOWN, aligned_edge=c.LEFT, buff=0.45))
                new = c.VGroup(poly, dots, row)
                self.play(c.FadeIn(new) if cur is None else c.ReplacementTransform(cur, new), run_time=1.0)
                cur = new
                self.wait(0.3)
            res = self.T(f"s = {ex['exact']}", 28, th.hi).next_to(cur[2], c.DOWN, aligned_edge=c.LEFT, buff=0.35)
            fit(c, res)
            self.play(c.Write(res), run_time=1.0)
            self.say("Mehr Sehnen, kürzere Stücke: die Länge strebt gegen s.", 24, th.good, wait=1.2)
            self.wait(1.0)

    return {"area_between": AreaBetweenScene, "improper": ImproperScene, "volume": VolumeScene,
            "arc_length": ArcLengthScene, "surface": SurfaceScene}
