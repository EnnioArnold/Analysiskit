"""
Numerische Integration (Folien SW13, Seiten 5, 7, 9, 13): Rechteck-, Trapez- und Simpson-Regel
mit n, 2n, 4n Streifen gegen das Integral, dazu Monte Carlo mit immer mehr Zufallspunkten.

h = (b − a)/n, x_k = a + k h, y_k = f(x_k). Gerechnet wird mit rechnen/numint.py, damit Animation
und Rechenweg dieselben Zahlen zeigen. Farben nur aus job.theme.
"""

from __future__ import annotations

SCENE_NAMES = {"rectangle_rule": "RectangleRuleScene", "trapezoid_rule": "TrapezoidRuleScene",
               "simpson_rule": "SimpsonRuleScene", "monte_carlo": "MonteCarloScene"}
RULE_SCENES = {"rectangle_rule": "rechteck", "trapezoid_rule": "trapez", "simpson_rule": "simpson"}
_TITLE = {"rechteck": "Rechteckregel", "trapez": "Trapezregel", "simpson": "Simpson-Regel"}
_FORMULA = {"rechteck": "A ≈ h (y₁ + y₂ + … + yₙ)",
            "trapez": "A ≈ h (y₀/2 + y₁ + … + yₙ₋₁ + yₙ/2)",
            "simpson": "A ≈ h/3 (y₀ + 4y₁ + 2y₂ + … + 4yₙ₋₁ + yₙ)"}


def steps(n: int, count: int = 4) -> list[int]:
    """n, 2n, 4n, … (count Schritte)."""
    return [n * 2 ** i for i in range(count)]


def batches(N: int, count: int = 5) -> list[int]:
    """Punktzahlen für Monte Carlo: wachsend bis N."""
    return sorted({max(1, N // 4 ** i) for i in range(count)} | {N}) if N > 0 else []


def make_rules(c):
    np, _num = c.np, c._num

    class QuadratureScene(c.AnaScene):
        """Streifen unter der Kurve; n verdoppelt sich, die Näherung läuft gegen A."""

        def shapes(self, fr, a, b, n, rule):
            th, fn = self.th, self.fn
            xs = np.linspace(a, b, n + 1)
            ys = fn(xs)
            sw = 1.5 if n > 16 else 2.5
            g = c.VGroup()
            if rule == "simpson":
                for k in range(0, n, 2):
                    coef = np.polyfit(xs[k:k + 3], ys[k:k + 3], 2)
                    t = np.linspace(xs[k], xs[k + 2], 30)
                    pts = [fr.p(xs[k], 0)] + [fr.p(u, np.polyval(coef, u)) for u in t] + [fr.p(xs[k + 2], 0)]
                    poly = c.Polygon(*pts, color=th.good, stroke_width=sw)
                    poly.set_fill(th.good, opacity=0.4)
                    g.add(poly)
            else:
                for k in range(n):
                    top = ((ys[k + 1], ys[k + 1]) if rule == "rechteck" else (ys[k], ys[k + 1]))
                    poly = c.Polygon(fr.p(xs[k], 0), fr.p(xs[k + 1], 0), fr.p(xs[k + 1], top[1]),
                                     fr.p(xs[k], top[0]), color=th.good, stroke_width=sw)
                    poly.set_fill(th.good, opacity=0.4)
                    g.add(poly)
            return g

        def construct(self):
            from ..rechnen.numint import quadrature
            th, job, fn = self.th, self.job, self.fn
            rule = RULE_SCENES[self.SCENE]
            a, b = float(job.a), float(job.b)
            lo, hi = self.xlim
            scan = c._scan(fn, lo, hi)
            ylim = tuple(job.ylim) if job.ylim else c._auto_ylim(scan, include=[0.0])
            fr = c.Frame((lo, hi), ylim, 8.2, 5.0, (-2.45, -0.25), trig=fn.trig, font=self.font)
            title = self.headline(job.title or _TITLE[rule])
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            graph, _ = self.graph(fr, fn, th.accent, scan)
            self.play(c.Create(graph), run_time=2.0)
            ends = c.VGroup(self.T("a", 24, th.muted).next_to(fr.p(a, 0), c.DOWN, buff=0.35),
                            self.T("b", 24, th.muted).next_to(fr.p(b, 0), c.DOWN, buff=0.35))
            self.play(c.FadeIn(ends), run_time=0.6)
            self.say(_FORMULA[rule], wait=0.5)
            panel = c.RIGHT * 4.85

            def info(res):
                rows = [self.T(f"n = {res.n}", 26), self.T(f"h = {_num(res.h, 4)}", 22, th.muted),
                        self.T(f"A ≈ {_num(res.approx, 6)}", 22, th.good)]
                if res.error is not None:
                    rows.append(self.T(f"Fehler {res.error:.1e}", 22, th.tangent))
                g = c.VGroup(*rows).arrange(c.DOWN, aligned_edge=c.LEFT, buff=0.22)
                return g.move_to(panel + c.UP * 1.9)

            cur, res = None, None
            for n in steps(int(job.n)):
                res = quadrature(job.f, a, b, n, rule)
                new = c.VGroup(self.shapes(fr, a, b, n, rule), info(res))
                if cur is None:
                    self.play(c.FadeIn(new), run_time=1.2)
                    self.say({"rechteck": "Höhe = Funktionswert am rechten Rand.",
                              "trapez": "Je zwei Nachbarpunkte mit einer Geraden verbinden.",
                              "simpson": "Je drei Punkte (Doppelstreifen) mit einer Parabel verbinden."}[rule],
                             wait=0.5)
                else:
                    self.play(c.ReplacementTransform(cur, new), run_time=1.4)
                cur = new
                self.wait(0.4)
            order = {"rechteck": "halbiert", "trapez": "geviertelt", "simpson": "durch 16 geteilt"}[rule]
            self.say(f"Doppeltes n: Fehler etwa {order}.", 24, th.good, wait=0.8)
            if res.exact is not None:
                self.say(f"∫ₐᵇ f dx = {_num(res.exact, 6)}", 24, th.good, wait=0.6)
            self.wait(1.5)

    return {key: type(SCENE_NAMES[key], (QuadratureScene,), {"SCENE": key}) for key in RULE_SCENES}


def make_monte_carlo(c):
    np, _num = c.np, c._num

    class MonteCarloScene(c.AnaScene):
        """Zufallspunkte im Rechteck: Treffer unter dem Graphen zählen."""

        def construct(self):
            from ..rechnen.numint import monte_carlo
            th, job, fn = self.th, self.job, self.fn
            a, b = float(job.a), float(job.b)
            N = int(job.n)
            res = monte_carlo(job.f, a, b, N)
            lo, hi = self.xlim
            scan = c._scan(fn, lo, hi)
            ylim = (min(0.0, c._auto_ylim(scan, include=[0.0])[0]), res.M * 1.08)
            fr = c.Frame((lo, hi), ylim, 8.2, 5.0, (-2.45, -0.25), trig=fn.trig, font=self.font)
            title = self.headline(job.title or "Monte-Carlo-Integration")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            graph, _ = self.graph(fr, fn, th.accent, scan)
            box = c.Polygon(fr.p(a, 0), fr.p(b, 0), fr.p(b, res.M), fr.p(a, res.M),
                            color=th.muted, stroke_width=2)
            self.play(c.Create(graph), c.Create(box), run_time=2.0)
            self.say("Zufallspunkte im Rechteck; Treffer = unter dem Graphen.", wait=0.5)
            panel = c.RIGHT * 4.85
            box_area = (b - a) * res.M
            cur, done = None, 0
            r = 0.045 if N <= 500 else 0.025
            for upto in batches(N):
                dots = c.VGroup(*(c.Dot(fr.p(px, py), radius=r, color=th.good if hit else th.bad)
                                  for px, py, hit in res.points[done:upto]))
                hits = sum(h for *_, h in res.points[:upto])
                panel_g = c.VGroup(self.T(f"N = {upto}", 26),
                                   self.T(f"Treffer = {hits}", 22, th.good),
                                   self.T(f"A ≈ {_num(hits / upto * box_area, 5)}", 22, th.accent))
                panel_g.arrange(c.DOWN, aligned_edge=c.LEFT, buff=0.22).move_to(panel + c.UP * 1.9)
                anims = [c.FadeIn(dots, lag_ratio=0.02)]
                anims.append(c.ReplacementTransform(cur, panel_g) if cur else c.FadeIn(panel_g))
                self.play(*anims, run_time=1.4)
                cur, done = panel_g, upto
                self.wait(0.3)
            self.say("A ≈ Treffer/N · (b − a)·M; Fehler fällt nur wie 1/√N.", 24, th.good, wait=0.8)
            if res.exact is not None:
                self.say(f"∫ₐᵇ f dx = {_num(res.exact, 6)}", 24, th.good, wait=0.6)
            self.wait(1.5)

    return MonteCarloScene


def make_all(c) -> dict:
    """Alle vier Szenen für anim._build_scenes()."""
    return {**make_rules(c), "monte_carlo": make_monte_carlo(c)}
