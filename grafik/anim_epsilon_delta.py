"""
Epsilon-Delta-Grenzwert (Folien SW2, Seite 7): ∀ε > 0 ∃δ > 0: x ∈ Uδ(x₀) ⟹ y ∈ Uε(L).

Zu jedem ε (job.hs, absteigend) wird das grösste δ gesucht, für das alle x mit
0 < |x − x₀| < δ im Streifen L ± ε landen. Farben nur aus job.theme.
"""

from __future__ import annotations


def limit_value(fn, x0: float):
    """Grenzwert L aus beiden Seiten (numerisch) oder None, wenn es keinen endlichen gibt."""
    import numpy as np
    t = 1e-6 * max(1.0, abs(x0))
    v = fn(np.array([x0 - t, x0 + t], dtype=float))
    if not np.all(np.isfinite(v)) or abs(v[0] - v[1]) > 1e-3 * max(1.0, abs(v[0])):
        return None
    return float((v[0] + v[1]) / 2)


def delta_for(fn, x0: float, L: float, eps: float, dmax: float = 3.0) -> float:
    """Grösstes δ ≤ dmax mit |f(x) − L| < ε für 0 < |x − x₀| < δ (Abtastung, mit 2 % Spiel)."""
    import numpy as np
    d = np.linspace(dmax / 4000, dmax, 4000)
    xs = np.concatenate([x0 - d, x0 + d])
    y = fn(xs)
    bad = ~(np.abs(y - L) < eps)            # nan zählt als verletzt
    dist = np.abs(xs - x0)
    return float(0.98 * (dist[bad].min() if bad.any() else dmax))


def make(c):
    """Baut die Szene; c ist der Namensraum aus anim._build_scenes (Manim-Klassen, Frame, ...)."""
    np, _num = c.np, c._num

    class EpsilonDeltaScene(c.AnaScene):
        """Zu jedem ε ein δ: der Graph bleibt im ε-Streifen, solange x im δ-Streifen liegt."""

        def band(self, fr, xr, yr, color):
            (xa, xb), (ya, yb) = xr, yr
            p = c.Polygon(fr.p(xa, ya), fr.p(xb, ya), fr.p(xb, yb), fr.p(xa, yb),
                          color=color, stroke_width=2.5)
            p.set_fill(color, opacity=0.18)
            return p

        def construct(self):
            th, job, fn = self.th, self.job, self.fn
            x0, lo, hi = float(job.x0), *self.xlim
            L = limit_value(fn, x0)
            scan = c._scan(fn, lo, hi)
            epss = sorted({abs(e) for e in job.hs if e}, reverse=True)
            ylim = tuple(job.ylim) if job.ylim else c._auto_ylim(
                scan, include=[L - epss[0], L + epss[0]])
            fr = c.Frame((lo, hi), ylim, 8.2, 5.0, (-2.45, -0.25), trig=fn.trig, font=self.font)
            title = self.headline(job.title or "Der Grenzwert: ε und δ")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            graph, _ = self.graph(fr, fn, th.accent, scan)
            self.play(c.Create(graph), run_time=2.0)
            vline = c.DashedLine(fr.p(x0, ylim[0]), fr.p(x0, ylim[1]), dash_length=0.12,
                                 color=th.muted, stroke_width=2.5)
            hline = c.DashedLine(fr.p(lo, L), fr.p(hi, L), dash_length=0.12,
                                 color=th.muted, stroke_width=2.5)
            x0lab = self.T("x₀", 24, th.muted).next_to(fr.p(x0, ylim[0]), c.UP, buff=0.1)
            llab = self.T("L", 24, th.muted).next_to(fr.p(lo, L), c.UP, buff=0.1)
            self.play(c.Create(vline), c.Create(hline), c.FadeIn(x0lab), c.FadeIn(llab),
                      c.FadeIn(self.hollow(fr.p(x0, L), th.good)), run_time=1.0)
            self.say("∀ε > 0 ∃δ > 0:  x ∈ Uδ(x₀)  ⟹  y ∈ Uε(L)", wait=0.6)

            panel = c.RIGHT * 4.85
            cur = None
            for k, eps in enumerate(epss):
                d = delta_for(fn, x0, L, eps)
                ybnd = self.band(fr, (lo, hi), (L - eps, L + eps), th.curved_right)
                xbnd = self.band(fr, (x0 - d, x0 + d), (ylim[0], ylim[1]), th.curved_left)
                txt = c.VGroup(self.T(f"ε = {_num(eps, 3)}", 26, th.curved_right),
                               self.T(f"δ = {_num(d, 3)}", 26, th.curved_left))
                txt.arrange(c.DOWN, aligned_edge=c.LEFT, buff=0.25).move_to(panel + c.UP * 2.2)
                new = c.VGroup(ybnd, xbnd, txt)
                if cur is None:
                    self.play(c.FadeIn(new), run_time=1.0)
                    self.say("Zuerst ε vorgeben, dann das passende δ finden.", wait=0.5)
                else:
                    self.play(c.ReplacementTransform(cur, new), run_time=1.3)
                cur = new
                self.wait(0.4)
            self.say(f"Wie klein ε auch ist: es gibt ein δ — der Grenzwert ist L = {_num(L, 3)}.",
                     24, th.good, wait=0.8)
            self.wait(1.5)

    return EpsilonDeltaScene
