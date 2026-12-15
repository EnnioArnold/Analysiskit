"""
Szenen zur Integralrechnung, deren Daten aus dem Ergebnis der Seite kommen (job.extra):

area_function   SW9   Flächenfunktion Fₐ(x) = ∫ₐˣ f(t) dt wächst mit x; Fₐ′ = f; Hauptsatz
antiderivative  SW9   Schar F + C: alle Stammfunktionen haben an jeder Stelle dieselbe Steigung f
integral_props  SW9   Additivität ∫ₐᶜ + ∫꜀ᵇ = ∫ₐᵇ, vertauschte und gleiche Grenzen
substitution    SW10  Fläche über x und Fläche über u (bzw. t) wachsen gleich schnell
parts           SW11  ∫ u·v′ dx = [u·v] − ∫ u′·v dx als drei Flächen bzw. Zahlen
recursion       SW11  Iₙ = xⁿeˣ − n·Iₙ₋₁: die Kette von I₀ bis Iₙ
"""

from __future__ import annotations

from .anim_hilfe import PANEL_X, fit, frame_for, panel, region, vline


def cumulative(fn, lo: float, hi: float, n: int = 600):
    """(xs, ∫_lo^x f) mit der Trapezregel; nicht endliche Werte zählen als 0."""
    import numpy as np
    xs = np.linspace(lo, hi, n + 1)
    ys = np.nan_to_num(fn(xs), nan=0.0, posinf=0.0, neginf=0.0)
    acc = np.concatenate([[0.0], np.cumsum((ys[:-1] + ys[1:]) / 2 * np.diff(xs))])
    return xs, acc


def integral(fn, lo: float, hi: float, n: int = 2000) -> float:
    """Orientiertes Integral ∫_lo^hi f (auch für lo > hi)."""
    return float(cumulative(fn, lo, hi, n)[1][-1])


def make_all(c):
    np, _num, _Fn = c.np, c._num, c._Fn

    class AreaFunctionScene(c.AnaScene):
        """Oben f mit wachsender Fläche ab a, unten der Graph von Fₐ, der dabei entsteht."""

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            a = float(job.a)
            end = float(job.b)
            lo, hi = self.xlim
            xs, acc = cumulative(fn, a, end)
            top, scan = frame_for(c, self, fn, lo, hi, width=8.2, height=2.55, center=(-2.45, 1.15))
            amin, amax = min(float(acc.min()), 0.0), max(float(acc.max()), 0.0)
            pad = 0.12 * ((amax - amin) or 1.0)
            bot = c.Frame((lo, hi), (amin - pad, amax + pad), 8.2, 2.3,
                          (-2.45, -2.0), trig=fn.trig, font=self.font)
            title = self.headline(job.title or "Flächenfunktion und Hauptsatz")
            self.play(c.Write(title), c.FadeIn(top.axes(th)), c.FadeIn(bot.axes(th)), run_time=1.4)
            g, _ = self.graph(top, fn, th.accent, scan)
            lab = c.VGroup(self.T("f", 24, th.accent).next_to(top.p(lo, top.ylim[1]), c.RIGHT, buff=0.15),
                           self.T("Fₐ", 24, th.tangent).next_to(bot.p(lo, bot.ylim[1]), c.RIGHT, buff=0.15))
            info = panel(c, self, [(f"f(x) = {ex['label']}", 24, th.text),
                                   ("Fₐ(x) = ∫ₐˣ f(t) dt", 24, th.tangent),
                                   (f"a = {_num(a, 3)}", 22, th.muted)], top=2.5)
            self.play(c.Create(g), c.FadeIn(lab), c.FadeIn(info), run_time=1.8)
            self.say("Fₐ(x) misst die orientierte Fläche unter f von a bis x.", wait=0.5)

            q = c.ValueTracker(0.0)

            def idx():
                return int(round(q.get_value() * (len(xs) - 1)))

            def shade():
                i = max(idx(), 1)
                pos = region(c, top, xs[:i + 1], np.maximum(fn(xs[:i + 1]), 0), None, th.good, 0.35)
                neg = region(c, top, xs[:i + 1], np.minimum(fn(xs[:i + 1]), 0), None, th.bad, 0.3)
                return c.VGroup(pos, neg)

            def trace():
                i = max(idx(), 1)
                m = c.VMobject(color=th.tangent, stroke_width=5)
                m.set_points_as_corners(bot.pts(xs[:i + 1], np.clip(acc[:i + 1], *bot.ylim)))
                return c.VGroup(m, self.dot(bot.p(xs[i], np.clip(acc[i], *bot.ylim)), th.tangent, 0.09))

            def readout():
                i = idx()
                return self.T(f"x = {_num(xs[i], 3)}    Fₐ(x) = {_num(acc[i], 4)}", 23, th.tangent).move_to(
                    c.RIGHT * PANEL_X + c.UP * 0.4)

            sh, tr, rd = c.always_redraw(shade), c.always_redraw(trace), c.always_redraw(readout)
            self.add(sh, tr, rd)
            self.play(q.animate.set_value(1.0), run_time=5.0, rate_func=c.linear)
            for m in (sh, tr, rd):
                m.clear_updaters()
            self.say("Wo f > 0 ist, steigt Fₐ; wo f < 0 ist, fällt Fₐ: Fₐ′(x) = f(x).", wait=1.0)
            value = float(acc[-1])
            res = panel(c, self, [("Hauptsatz:", 22, th.muted),
                                  ("∫ₐᵇ f(x) dx = F(b) − F(a)", 24, th.hi),
                                  (f"= {_num(value, 4)}", 28, th.hi)], top=-0.2)
            self.play(c.Write(res), run_time=1.2)
            self.say(f"Mit einer Stammfunktion F: Fläche von a bis b = F(b) − F(a) = {_num(value, 4)}.",
                     23, th.good, wait=1.2)
            self.wait(1.0)

    class AntiderivativeScene(c.AnaScene):
        """Die Schar F + C; an einer festen Stelle sind alle Tangenten parallel mit Steigung f."""

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            lo, hi = self.xlim
            F = _Fn(ex["F"])
            Fscan = c._scan(F, lo, hi)
            vals = Fscan.values()
            spread = float(np.ptp(vals)) if vals.size else 2.0
            step = max(spread / 4, 0.5)
            Cs = [-2, -1, 0, 1, 2]
            ylim = c._auto_ylim(Fscan, include=[0.0, float(vals.min()) - 2 * step if vals.size else -2,
                                                float(vals.max()) + 2 * step if vals.size else 2])
            fr = c.Frame((lo, hi), ylim, 8.2, 5.0, (-2.45, -0.25), trig=fn.trig, font=self.font)
            title = self.headline(job.title or "Stammfunktionen: F + C")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            info = panel(c, self, [(f"f(x) = {_pretty_label(ex, 'f_label', job.f)}", 24, th.text),
                                   (f"F(x) = {ex['label']} + C", 24, th.tangent)], top=2.4)
            self.play(c.FadeIn(info), run_time=0.8)
            curves = c.VGroup()
            for C in Cs:
                shift = C * step
                G = _Fn(call=lambda x, s=shift: F(x) + s, expr=None)
                g, _ = self.graph(fr, G, th.tangent if C == 0 else th.secant, width=5 if C == 0 else 3)
                curves.add(g)
            self.play(c.Create(curves[2]), run_time=1.4)
            self.say("Eine Stammfunktion F: abgeleitet ergibt sie f.", wait=0.4)
            self.play(*(c.Create(g) for i, g in enumerate(curves) if i != 2), run_time=1.6)
            self.say("Jede Verschiebung F + C ist auch eine Stammfunktion, denn (C)′ = 0.", wait=0.6)
            x1 = lo + 0.62 * (hi - lo)
            m = self.safe(fn, x1, 0.0)
            ticks = c.VGroup()
            for C in Cs:
                y = self.safe(F, x1, 0.0) + C * step
                if fr.ylim[0] < y < fr.ylim[1]:
                    ticks.add(fr.line(x1, y, m, th.hi, 4, xrange=(x1 - 0.09 * (hi - lo), x1 + 0.09 * (hi - lo))),
                              self.dot(fr.p(x1, y), th.hi, 0.07))
            guide = c.DashedLine(fr.p(x1, fr.ylim[0]), fr.p(x1, fr.ylim[1]), dash_length=0.1,
                                 color=th.muted, stroke_width=2)
            self.play(c.FadeIn(guide), c.Create(ticks), run_time=1.4)
            res = panel(c, self, [(f"bei x = {_num(x1, 3)}:", 22, th.muted),
                                  (f"Steigung überall f(x) = {_num(m, 4)}", 24, th.hi)], top=0.2)
            self.play(c.Write(res), run_time=1.0)
            self.say("Alle Tangenten an derselben Stelle sind parallel: F′ = f für jedes C.",
                     24, th.good, wait=1.2)
            self.wait(1.0)

    class IntegralPropsScene(c.AnaScene):
        """Fläche von a bis c plus Fläche von c bis b; vertauschte Grenzen drehen das Vorzeichen."""

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            a, b, cc = float(job.a), float(job.b), float(ex["c"])
            lo, hi = self.xlim
            fr, scan = frame_for(c, self, fn, lo, hi)
            title = self.headline(job.title or "Eigenschaften bestimmter Integrale")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            g, _ = self.graph(fr, fn, th.accent, scan)
            info = panel(c, self, [(f"f(x) = {ex['label']}", 24, th.text)], top=2.5)
            self.play(c.Create(g), c.FadeIn(info), run_time=1.6)
            marks = c.VGroup()
            for v, name in ((a, "a"), (cc, "c"), (b, "b")):
                marks.add(vline(c, fr, v, self.safe(fn, v, 0.0), th.muted),
                          self.T(name, 26, th.text).next_to(fr.p(v, 0), c.UP + c.RIGHT, buff=0.08))
            self.play(c.FadeIn(marks), run_time=0.8)
            v1, v2 = integral(fn, a, cc), integral(fn, cc, b)
            left, right = (min(a, cc), max(a, cc)), (min(cc, b), max(cc, b))
            xs1, xs2 = np.linspace(*left, 300), np.linspace(*right, 300)
            r1 = region(c, fr, xs1, fn(xs1), None, th.good, 0.4)
            r2 = region(c, fr, xs2, fn(xs2), None, th.tangent, 0.35)
            row1 = self.T(f"∫ₐᶜ f dx = {_num(v1, 4)}", 24, th.good)
            row2 = self.T(f"∫꜀ᵇ f dx = {_num(v2, 4)}", 24, th.tangent)
            rows = c.VGroup(row1, row2).arrange(c.DOWN, aligned_edge=c.LEFT, buff=0.22)
            rows.move_to(c.RIGHT * PANEL_X + c.UP * 1.6, aligned_edge=c.UP)
            self.play(c.FadeIn(r1), c.FadeIn(row1), run_time=1.0)
            self.play(c.FadeIn(r2), c.FadeIn(row2), run_time=1.0)
            self.say("Additivität: die Teilflächen setzen sich zusammen.", wait=0.4)
            tot = self.T(f"∫ₐᵇ f dx = {_num(v1 + v2, 4)}", 26, th.hi)
            tot.next_to(rows, c.DOWN, aligned_edge=c.LEFT, buff=0.35)
            self.play(c.Write(tot), run_time=1.0)
            self.say("∫ₐᶜ f dx + ∫꜀ᵇ f dx = ∫ₐᵇ f dx", 26, th.good, wait=0.8)
            swap = self.T(f"∫ᵇₐ f dx = −∫ₐᵇ f dx = {_num(-(v1 + v2), 4)}", 24, th.bad)
            swap.next_to(tot, c.DOWN, aligned_edge=c.LEFT, buff=0.35)
            same = self.T("∫ₐᵃ f dx = 0", 24, th.muted).next_to(swap, c.DOWN, aligned_edge=c.LEFT, buff=0.25)
            self.play(c.Write(swap), run_time=1.0)
            self.say("Vertauschte Grenzen: gleiche Fläche, anderes Vorzeichen.", wait=0.6)
            self.play(c.Write(same), run_time=0.8)
            self.say("Gleiche Grenzen: keine Breite, also keine Fläche.", 24, th.good, wait=1.0)
            self.wait(1.0)

    class SubstitutionScene(c.AnaScene):
        """Links die Fläche über x, rechts über u (bzw. t): beide wachsen zum selben Wert."""

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            a, b = float(job.a), float(job.b)
            sa, sb = float(ex["ua"]), float(ex["ub"])
            var, mode = ex["var"], ex.get("mode", "u")
            H, G = _Fn(ex["h"]), _Fn(ex["g"])        # Integrand in var; Abbildung (siehe mode)
            lx, rx = self.xlim, tuple(ex["slim"])
            left, lscan = frame_for(c, self, fn, *lx, width=5.6, height=4.2, center=(-3.45, -0.55))
            right, rscan = frame_for(c, self, H, *rx, width=5.6, height=4.2, center=(3.45, -0.55))
            title = self.headline(job.title or "Integration durch Substitution")
            self.play(c.Write(title), c.FadeIn(left.axes(th)), c.FadeIn(right.axes(th)), run_time=1.4)
            gl, _ = self.graph(left, fn, th.accent, lscan)
            gr, _ = self.graph(right, H, th.tangent, rscan)
            hl = self.T(f"f(x) = {ex['label_f']}", 22, th.accent).next_to(left.p(lx[0], left.ylim[1]), c.UP,
                                                                          aligned_edge=c.LEFT, buff=0.15)
            hr = self.T(f"{ex['label_h']}", 22, th.tangent).next_to(right.p(rx[0], right.ylim[1]), c.UP,
                                                                    aligned_edge=c.LEFT, buff=0.15)
            self.play(c.Create(gl), c.Create(gr), c.FadeIn(hl), c.FadeIn(hr), run_time=1.8)
            self.say(f"Substitution {ex['label_g']}: das Integral wandert von x nach {var}.", wait=0.6)

            def pos(qv):
                if mode == "u":
                    x = a + qv * (b - a)
                    return x, self.safe(G, x, sa)
                s = sa + qv * (sb - sa)
                return self.safe(G, s, a), s

            q = c.ValueTracker(0.001)

            def shades():
                x, s = pos(q.get_value())
                xs = np.linspace(min(a, x), max(a, x), 160)
                ss = np.linspace(min(sa, s), max(sa, s), 160)
                return c.VGroup(region(c, left, xs, fn(xs), None, th.good, 0.4),
                                region(c, right, ss, H(ss), None, th.good, 0.4),
                                self.dot(left.p(x, 0), th.hi, 0.08), self.dot(right.p(s, 0), th.hi, 0.08))

            def readouts():
                x, s = pos(q.get_value())
                il, ir = integral(fn, a, x, 600), integral(H, sa, s, 600)
                return c.VGroup(
                    self.T(f"x = {_num(x, 3)}:  ∫ f dx = {_num(il, 4)}", 22, th.text).move_to(
                        left.p(np.mean(lx), left.ylim[0]) + c.DOWN * 0.55),
                    self.T(f"{var} = {_num(s, 3)}:  ∫ … d{var} = {_num(ir, 4)}", 22, th.text).move_to(
                        right.p(np.mean(rx), right.ylim[0]) + c.DOWN * 0.55))

            sh, rd = c.always_redraw(shades), c.always_redraw(readouts)
            self.add(sh, rd)
            self.play(q.animate.set_value(1.0), run_time=5.0, rate_func=c.linear)
            for m in (sh, rd):
                m.clear_updaters()
            self.say(f"Die Grenzen wandern mit: x = {_num(a, 3)} … {_num(b, 3)} wird "
                     f"{var} = {_num(sa, 3)} … {_num(sb, 3)}.", 23, wait=0.8)
            self.say(f"Beide Flächen sind gleich: Wert {_num(float(ex['value']), 4)}.", 24, th.good, wait=1.2)
            self.wait(1.0)

    class PartsScene(c.AnaScene):
        """∫ u·v′ als Fläche, dann der Randterm [u·v] und die Fläche ∫ u′·v."""

        def construct(self):
            th, job, fn, ex = self.th, self.job, self.fn, self.job.extra
            a, b = float(job.a), float(job.b)
            lo, hi = self.xlim
            U, V, dU = _Fn(ex["u"]), _Fn(ex["v"]), _Fn(ex["du"])
            UV = _Fn(call=lambda x: U(x) * V(x), expr=None)
            dUV = _Fn(call=lambda x: dU(x) * V(x), expr=None)
            fr, scan = frame_for(c, self, fn, lo, hi,
                                 include=[*UV(np.array([a, b])), *dUV(np.linspace(a, b, 40))])
            title = self.headline(job.title or "Partielle Integration")
            self.play(c.Write(title), c.FadeIn(fr.axes(th)), run_time=1.4)
            info = panel(c, self, [(f"u = {ex['u_label']}", 24, th.text),
                                   (f"v′ = {ex['dv_label']}", 24, th.text),
                                   (f"u′ = {ex['du_label']},  v = {ex['v_label']}", 22, th.muted)], top=2.5)
            g, _ = self.graph(fr, fn, th.accent, scan)
            self.play(c.Create(g), c.FadeIn(info), run_time=1.8)
            xs = np.linspace(a, b, 300)
            r1 = region(c, fr, xs, fn(xs), None, th.good, 0.4)
            I1 = integral(fn, a, b)
            row1 = self.T(f"∫ₐᵇ u·v′ dx = {_num(I1, 4)}", 24, th.good)
            row1.move_to(c.RIGHT * PANEL_X + c.UP * 0.3, aligned_edge=c.LEFT).align_to(info, c.LEFT)
            self.play(c.FadeIn(r1), c.Write(row1), run_time=1.2)
            self.say("Gesucht: die Fläche unter u·v′.", wait=0.5)

            uvg, _ = self.graph(fr, UV, th.tangent, width=3)
            ua, ub = float(UV(np.array([a]))[0]), float(UV(np.array([b]))[0])
            ends = c.VGroup(self.dot(fr.p(a, ua), th.tangent), self.dot(fr.p(b, ub), th.tangent),
                            vline(c, fr, a, ua, th.tangent), vline(c, fr, b, ub, th.tangent))
            sub = f"({_num(ua, 4)})" if ua < 0 else _num(ua, 4)
            row2 = self.T(f"[u·v]ₐᵇ = {_num(ub, 4)} − {sub} = {_num(ub - ua, 4)}", 22, th.tangent)
            fit(c, row2.next_to(row1, c.DOWN, aligned_edge=c.LEFT, buff=0.3))
            self.play(c.FadeOut(r1), c.Create(uvg), c.FadeIn(ends), c.Write(row2), run_time=1.6)
            self.say("Randterm: u·v an der oberen minus an der unteren Grenze.", wait=0.6)

            dg, _ = self.graph(fr, dUV, th.derivative, width=4)
            r3 = region(c, fr, xs, dUV(xs), None, th.derivative, 0.35)
            I3 = integral(dUV, a, b)
            row3 = self.T(f"∫ₐᵇ u′·v dx = {_num(I3, 4)}", 22, th.derivative)
            row3.next_to(row2, c.DOWN, aligned_edge=c.LEFT, buff=0.3)
            self.play(c.FadeOut(uvg), c.FadeOut(ends), c.Create(dg), c.FadeIn(r3), c.Write(row3), run_time=1.6)
            self.say("Das neue Integral: u′·v ist einfacher als u·v′.", wait=0.6)
            res = self.T(f"{_num(ub - ua, 4)} − {_num(I3, 4)} = {_num(ub - ua - I3, 4)}", 26, th.hi)
            fit(c, res.next_to(row3, c.DOWN, aligned_edge=c.LEFT, buff=0.4))
            self.play(c.Write(res), c.Indicate(row1, color=th.hi), run_time=1.4)
            self.say("∫ u·v′ dx = [u·v] − ∫ u′·v dx", 26, th.good, wait=1.2)
            self.wait(1.0)

    class RecursionScene(c.AnaScene):
        """Iₙ = xⁿeˣ − n·Iₙ₋₁: Zeile für Zeile von I₀ bis Iₙ."""

        def construct(self):
            th, job, ex = self.th, self.job, self.job.extra
            title = self.headline(job.title or "Rekursion durch partielle Integration")
            self.play(c.Write(title), run_time=1.2)
            rule = self.T(ex["rule"], 30, th.hi).move_to(c.UP * 2.2)
            self.play(c.Write(rule), run_time=1.2)
            self.say("Einmal partiell integrieren (u = xⁿ, v′ = eˣ) gibt die Rekursionsformel.", wait=0.6)
            rows = c.VGroup()
            for i, (left, right) in enumerate(ex["rows"]):
                r = c.VGroup(self.T(left, 24, th.tangent if i else th.good),
                             self.T(f"= {right}", 24, th.text))
                r.arrange(c.RIGHT, buff=0.3)
                rows.add(r)
            rows.arrange(c.DOWN, aligned_edge=c.LEFT, buff=0.3)
            if rows.height > 4.6:
                rows.scale(4.6 / rows.height)
            rows.move_to(c.DOWN * 0.45)
            for i, r in enumerate(rows):
                self.play(c.FadeIn(r, shift=c.RIGHT * 0.2), run_time=0.9)
                if i == 0:
                    self.say("Start: I₀ = ∫ eˣ dx = eˣ.", wait=0.3)
                elif i == 1:
                    self.say("Jedes Iₖ setzt das vorige Iₖ₋₁ ein.", wait=0.3)
                self.wait(0.3)
            self.play(c.Indicate(rows[-1], color=th.hi), run_time=1.2)
            self.say("Probe: Iₙ abgeleitet ergibt xⁿeˣ (+ C nicht vergessen).", 24, th.good, wait=1.2)
            self.wait(1.0)

    def _pretty_label(ex, key, fallback):
        return ex.get(key) or fallback

    return {"area_function": AreaFunctionScene, "antiderivative": AntiderivativeScene,
            "integral_props": IntegralPropsScene, "substitution": SubstitutionScene,
            "parts": PartsScene, "recursion": RecursionScene}
