"""
Riemann-Summen (Folien SW8, Seite 5-8): Ober- und Untersumme gegen das Integral.

Δx = (b − a)/n, x_k = a + k·Δx. Je Teilintervall zählt das Minimum (Untersumme) bzw.
das Maximum (Obersumme) von f. n verdoppelt sich von Schritt zu Schritt, bis die
Summen bei A = ∫ₐᵇ f(x) dx zusammenlaufen. Farben nur aus job.theme.
"""

from __future__ import annotations


def sums(fn, a: float, b: float, n: int) -> tuple[float, float]:
    """(Untersumme, Obersumme) mit n gleich breiten Rechtecken, Extrema aus 25 Stützstellen."""
    import numpy as np
    dx = (b - a) / n
    xs = a + dx * (np.arange(n)[:, None] + np.linspace(0, 1, 25)[None, :])
    y = fn(xs.ravel()).reshape(xs.shape)
    return float(dx * y.min(axis=1).sum()), float(dx * y.max(axis=1).sum())


def integral(fn, a: float, b: float) -> float:
    """Referenzwert A (Trapezregel, 20000 Streifen)."""
    import numpy as np
    xs = np.linspace(a, b, 20001)
    y = fn(xs)
    return float(((y[:-1] + y[1:]) / 2).sum() * (b - a) / 20000)


def steps(n: int, count: int = 4) -> list[int]:
    """n, 2n, 4n, ... (count Schritte)."""
    return [n * 2 ** i for i in range(count)]


def make(c):
    np, _num = c.np, c._num

    class RiemannScene(c.AnaScene):
        """Rechtecke unter der Kurve: Untersumme steigt, Obersumme fällt, beide gegen A."""

        def rects(self, fr, a, b, n):
            """(Untersumme-Rechtecke gefüllt, Obersumme-Rechtecke als Rahmen)."""
            th, fn = self.th, self.fn
            dx = (b - a) / n
            low, up = c.VGroup(), c.VGroup()
            for k in range(n):
                xa = a + k * dx
                y = fn(np.linspace(xa, xa + dx, 25))
                for grp, h, col, op in ((low, y.min(), th.good, 0.45), (up, y.max(), th.tangent, 0.0)):
                    r = c.Polygon(fr.p(xa, 0), fr.p(xa + dx, 0), fr.p(xa + dx, h), fr.p(xa, h),
                                  color=col, stroke_width=1.5 if n > 16 else 2.5)
                    r.set_fill(col, opacity=op)
                    grp.add(r)
            return low, up

        def construct(self):
            th, job, fn = self.th, self.job, self.fn
            a, b = float(job.a), float(job.b)
            lo, hi = self.xlim
            scan = c._scan(fn, lo, hi)
            ns = steps(int(job.n))
            ylim = tuple(job.ylim) if job.ylim else c._auto_ylim(scan, include=[0.0])
            fr = c.Frame((lo, hi), ylim, 8.2, 5.0, (-2.45, -0.25), trig=fn.trig, font=self.font)
            title = self.headline(job.title or "Riemann-Summen: Ober- und Untersumme")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            graph, _ = self.graph(fr, fn, th.accent, scan)
            self.play(c.Create(graph), run_time=2.0)
            ends = c.VGroup(*(c.DashedLine(fr.p(v, 0), fr.p(v, fn(np.array([v]))[0]),
                                           dash_length=0.1, color=th.muted, stroke_width=2.5)
                              for v in (a, b)),
                            self.T("a", 24, th.muted).next_to(fr.p(a, 0), c.DOWN, buff=0.35),
                            self.T("b", 24, th.muted).next_to(fr.p(b, 0), c.DOWN, buff=0.35))
            self.play(c.FadeIn(ends), run_time=0.8)
            self.say("Gesucht: A = ∫ₐᵇ f(x) dx — die Fläche unter dem Graphen.", wait=0.5)

            A = integral(fn, a, b)
            panel = c.RIGHT * 4.85

            def info(n):
                u, o = sums(fn, a, b, n)
                g = c.VGroup(self.T(f"n = {n}", 26),
                             self.T(f"Δx = {_num((b - a) / n, 3)}", 22, th.muted),
                             self.T(f"Untersumme = {_num(u, 4)}", 22, th.good),
                             self.T(f"Obersumme = {_num(o, 4)}", 22, th.tangent))
                g.arrange(c.DOWN, aligned_edge=c.LEFT, buff=0.22).move_to(panel + c.UP * 1.9)
                return g

            cur = None
            for n in ns:
                low, up = self.rects(fr, a, b, n)
                new = c.VGroup(low, up, info(n))
                if cur is None:
                    self.play(c.FadeIn(new), run_time=1.2)
                    self.say("n Rechtecke: Untersumme (innen) und Obersumme (aussen).", wait=0.5)
                else:
                    self.play(c.ReplacementTransform(cur, new), run_time=1.4)
                cur = new
                self.wait(0.3)
            self.say(f"Für n → ∞ laufen beide gegen A = {_num(A, 4)}.", 24, th.good, wait=0.8)
            self.wait(1.5)

    return RiemannScene
