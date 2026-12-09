"""
Startseite: Hero-Band (Orange mit Glow und Pink-Verlauf) und die
Semesterwochen SW1–SW13 als Kacheln; ein Klick öffnet die passende Seite.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QRadialGradient
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

import anakit_qt as Q
from anakit import design as D

# (Woche, Titel, Inhalt, Ziel in der Navigation)
WOCHEN = [
    ("SW 1", "Sekanten und Tangenten", "Differenzenquotient, Tangentengleichung, Ableitung aus der Definition",
     "Steigung & Tangente"),
    ("SW 2", "Grenzwerte und Stetigkeit", "lim, einseitige Grenzwerte, ε-δ, Stetigkeit", "Grenzwerte"),
    ("SW 3", "Ableitungsregeln", "Potenz-, Produkt-, Quotienten- und Kettenregel", "Ableiten"),
    ("SW 4", "Kurvendiskussion", "Monotonie, Extrema, Krümmung, Wendepunkte", "Kurvendiskussion"),
    ("SW 5", "Numerik", "Bisektion, Newton, numerisch differenzieren", "Numerik"),
    ("SW 6", "Höhere Ableitungen", "Sonderfälle, Funktionsüberblick, Taylor und MacLaurin", "Höhere Ableitungen"),
    ("SW 7", "Optimierung", "Zielfunktion, Nebenbedingung, Kurvendiskussion wie im Unterricht", "Optimierung"),
    ("SW 8", "Bestimmtes Integral", "Rechtecksummen, Grenzwert der Obersumme, Faulhaber", "Integral"),
    ("SW 9", "Unbestimmtes Integral", "Stammfunktion, Flächenfunktion, Hauptsatz", "Hauptsatz"),
    ("SW 10", "Substitution", "u = g(x), x = φ(t), Grenzen mitsubstituieren", "Substitution"),
    ("SW 11", "Partielle Integration", "∫ u·v′, zyklische Fälle, Rekursion Iₙ", "Partielle Integration"),
    ("SW 12", "Anwendungen", "Fläche zwischen Graphen, uneigentlich, Volumen, Bogenlänge", "Anwendungen"),
    ("SW 13", "Numerische Integration", "Rechteck-, Trapez-, Simpson-Regel, Monte Carlo", "Numerische Integration"),
]


class HeroBand(QFrame):
    """Orange Fläche mit warmem Glow oben rechts und Pink-Verlauf unten links (nur Atmosphäre)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(300)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        path = QPainterPath()
        path.addRoundedRect(r, D.RADIUS["lg"], D.RADIUS["lg"])
        p.setClipPath(path)
        p.fillRect(r, QColor(D.PRIMARY))
        for fx, fy, rad, farbe, a in ((0.85, 0.1, 0.65, D.HERO_GLOW, 0.95),
                                      (0.1, 1.05, 0.55, D.HERO_PINK, 0.75),
                                      (0.55, 1.2, 0.4, D.HERO_GLOW, 0.5)):
            c = QColor(farbe)
            g = QRadialGradient(QPointF(fx * r.width(), fy * r.height()), rad * r.width())
            c.setAlphaF(a)
            g.setColorAt(0, c)
            c.setAlphaF(0)
            g.setColorAt(1, c)
            p.fillRect(r, g)


class Kachel(QPushButton):
    """Eine Semesterwoche; flach, Hairline, beim Überfahren Tinten-Rand."""

    def __init__(self, woche, titel, text, parent=None):
        super().__init__(parent)
        self.setObjectName("tile")
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(132)
        self.setAccessibleName(f"{woche}: {titel}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(6)
        lay.addWidget(Q.label(woche, 12, "blue", weight=QFont.DemiBold))
        lay.addWidget(Q.label(titel, 18, weight=QFont.DemiBold, wrap=True))
        lay.addWidget(Q.label(text, 13, "sec", wrap=True))
        lay.addStretch(1)
        for lb in self.findChildren(Q.QLabel):
            lb.setAttribute(Qt.WA_TransparentForMouseEvents)
            lb.setTextInteractionFlags(Qt.NoTextInteraction)


class StartSeite(QWidget):
    gehe = Signal(str)          # Name des Navigationseintrags

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 32, 32, 48)
        outer.setSpacing(0)

        self.hero = HeroBand()
        hl = QVBoxLayout(self.hero)
        hl.setContentsMargins(48, 44, 48, 44)
        hl.setSpacing(0)
        hl.addWidget(self._weiss(Q.label("ANA-G · HSLU · Analysis", 14, weight=QFont.DemiBold)))
        hl.addSpacing(16)
        hl.addWidget(self._weiss(Q.label("Analysis,\nSchritt für Schritt.", 56,
                                         weight=QFont.Bold, display=True, wrap=True)))
        hl.addSpacing(16)
        hl.addWidget(self._weiss(Q.label(
            "Jede Rechnung mit Eingabe, exaktem Rechenweg, Zeichnung und "
            "Animation — Notation wie in den Folien.", 18, wrap=True)))
        hl.addSpacing(28)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(Q.pill("Mit SW 1 beginnen", "hero", lambda: self.gehe.emit("Steigung & Tangente")))
        row.addStretch(1)
        hl.addLayout(row)
        hl.addStretch(1)
        outer.addWidget(self.hero)

        outer.addSpacing(48)
        outer.addWidget(Q.label("Semesterwochen", 32, weight=QFont.Bold, display=True))
        outer.addSpacing(8)
        outer.addWidget(Q.label("Wähle eine Woche — die Seite öffnet mit der passenden Rechnung.",
                                16, "sec", wrap=True))
        outer.addSpacing(24)
        grid = QGridLayout()
        grid.setSpacing(16)
        self.kacheln = []
        for i, (woche, titel, text, ziel) in enumerate(WOCHEN):
            k = Kachel(woche, titel, text)
            k.clicked.connect(lambda _=False, z=ziel: self.gehe.emit(z))
            grid.addWidget(k, i // 3, i % 3)
            self.kacheln.append(k)
        outer.addLayout(grid)
        outer.addStretch(1)

    @staticmethod
    def _weiss(lb):
        lb.setProperty("colorKey", None)
        lb.setStyleSheet(f"color: {D.ON_DARK}; background: transparent;")
        return lb

    def restyle(self):
        pass
