"""
Gemeinsame Bausteine der Szenen aus GROUP_SCENES (anim_differenzieren, anim_integralrechnung,
anim_anwendungen): Koordinatenfeld passend zu f, Fläche zwischen zwei Kurven, Infotafel rechts.
"""

from __future__ import annotations

#: Mitte der Infotafel rechts neben dem Koordinatenfeld (wie bei Riemann und Numint).
PANEL_X = 4.85


def frame_for(c, scene, fn, lo: float, hi: float, include=(), width=8.2, height=5.0,
              center=(-2.45, -0.25)):
    """Koordinatenfeld über [lo, hi], y-Bereich aus der Abtastung von f (0 immer drin)."""
    scan = c._scan(fn, lo, hi)
    ylim = tuple(scene.job.ylim) if scene.job.ylim else c._auto_ylim(scan, include=[0.0, *include])
    fr = c.Frame((lo, hi), ylim, width, height, center, trig=fn.trig, font=scene.font)
    return fr, scan


def region(c, fr, xs, top, bottom=None, color="#000000", opacity=0.35):
    """Gefüllte Fläche zwischen top(x) und bottom(x) (ohne bottom: bis zur x-Achse)."""
    np = c.np
    xs = np.asarray(xs, dtype=float)
    t = np.clip(np.asarray(top, dtype=float), *fr.ylim)
    b = np.zeros_like(xs) if bottom is None else np.clip(np.asarray(bottom, dtype=float), *fr.ylim)
    ok = np.isfinite(t) & np.isfinite(b)
    if ok.sum() < 2:
        return c.VGroup()
    xs, t, b = xs[ok], t[ok], b[ok]
    pts = [fr.p(x, y) for x, y in zip(xs, t)] + [fr.p(x, y) for x, y in zip(xs[::-1], b[::-1])]
    poly = c.Polygon(*pts, stroke_width=0)
    poly.set_fill(color, opacity=opacity)
    return poly


def panel(c, scene, rows, top=1.9, x=PANEL_X):
    """Infotafel: Zeilen (Text, Grösse, Farbe) untereinander, linksbündig, oben bei `top`."""
    g = c.VGroup(*(scene.T(text, size, color) for text, size, color in rows))
    g.arrange(c.DOWN, aligned_edge=c.LEFT, buff=0.22)
    g.move_to(c.RIGHT * x + c.UP * top, aligned_edge=c.UP)
    return fit(c, g)


#: Rechter Bereich neben dem Graphen (Bild ist ±7.11 breit; der Graph endet bei etwa x = 1.7).
PANEL_LEFT, PANEL_RIGHT = 1.95, 6.95


def fit(c, m):
    """Zu breite Tafeln verkleinern und in den rechten Bereich schieben."""
    room = PANEL_RIGHT - PANEL_LEFT
    if m.get_width() > room:
        m.scale(room / m.get_width(), about_edge=c.UP)
    if m.get_right()[0] > PANEL_RIGHT:
        m.shift(c.LEFT * (m.get_right()[0] - PANEL_RIGHT))
    if m.get_left()[0] < PANEL_LEFT:
        m.shift(c.RIGHT * (PANEL_LEFT - m.get_left()[0]))
    return m


def vline(c, fr, x, y, color, width=2.5):
    """Gestrichelte Senkrechte von der x-Achse bis (x, y)."""
    y = min(max(y, fr.ylim[0]), fr.ylim[1])   # Polstellen: nicht über den Rahmen hinaus
    return c.DashedLine(fr.p(x, 0), fr.p(x, y), dash_length=0.1, color=color, stroke_width=width)
