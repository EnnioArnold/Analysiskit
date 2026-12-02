"""
Gestaltungs-Token von anakit: EINE Stelle für Farben, Radien, Schriften, Abstände.

Die App (Qt), die Zeichnungen (Matplotlib) und die Animationen (Manim) lesen
alle von hier. Vorlage ist das Replicate-Designsystem (getdesign.md/replicate):
warmes Creme als Seite, Tinte als Text, flache Flächen mit 1-px-Haarlinie,
keine Schatten, Pillen für alles Interaktive, Orange als einziger Akzent.
Schriften (SIL OFL, statisch) liegen in grafik/assets/fonts: Bricolage Grotesque
(Display, Ersatz für rb-freigeist-neue), Geist (UI), JetBrains Mono (Code).

Das Modul kennt weder Qt noch Matplotlib noch Manim.
"""

from __future__ import annotations

from pathlib import Path

# --- Rohfarben ---------------------------------------------------------------
PRIMARY, PRIMARY_DEEP = "#ea2804", "#c01f00"     # Orange: einziger Akzent; Hover/Fehler
HERO_GLOW, HERO_PINK = "#ff6a3d", "#f4a8a0"      # Glow/Partikel, Rosa
INK, BODY, CHARCOAL = "#202020", "#3a3a3a", "#575757"
MUTE, ASH, STONE, ON_DARK = "#646464", "#8d8d8d", "#bbbbbb", "#fcfcfc"
CANVAS, SURFACE_BONE, CARD = "#f9f7f3", "#f3f0e8", "#ffffff"
SURFACE_DARK, SURFACE_DEEP = "#202020", "#000000"
HAIRLINE, HAIRLINE_SOLID = "rgba(32,32,32,0.12)", "#dfddda"   # Qt / deckend (Matplotlib)
DIVIDER_DARK_SOLID = "#4d4d4d"
SUCCESS, RING_FOCUS = "#2b9a66", "rgba(59,130,246,0.5)"
ERROR = PRIMARY_DEEP

# Alt-Namen, die plots/anim/App noch lesen.
INK_ACTIVE, MUTED, MUTED_SOFT = INK, MUTE, ASH
HAIRLINE_STRONG, HAIRLINE_SOFT = STONE, SURFACE_BONE
CANVAS_SOFT, DARK_CANVAS, DARK_CARD = CANVAS, SURFACE_DEEP, SURFACE_DARK

#: Orange-Töne als Atmosphäre (Partikel, Orbs), nie als Füllung von Controls.
ORBS = dict(glow=HERO_GLOW, pink=HERO_PINK, primary=PRIMARY, bone=SURFACE_BONE,
            mint=SURFACE_BONE, peach=HERO_GLOW, lavender=HERO_PINK, sky=SURFACE_BONE, rose=HERO_PINK)
DEEP = dict(mint=SUCCESS, peach=HERO_GLOW, lavender=PRIMARY, sky=CHARCOAL, rose=HERO_PINK)
DEEP_DARK = dict(mint="#3dbf85", peach=HERO_GLOW, lavender=HERO_GLOW, sky=STONE, rose=HERO_PINK)

# --- Radien, Abstände, Schriften ---------------------------------------------
RADIUS = dict(card=10, input=6, pill=9999, small=4, xs=4, sm=6, md=10, lg=16, full=9999)
SPACE = dict(xxs=2, xs=4, sm=8, md=12, base=16, lg=24, xl=32, xxl=48, section=96)
FONT_DISPLAY = ["Bricolage Grotesque", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
FONT_UI = ["Geist", "Helvetica Neue", "Helvetica", "Arial", ".AppleSystemUIFont",
           "Segoe UI", "DejaVu Sans"]
FONT_MONO = ["JetBrains Mono", "SF Mono", "Menlo", "Consolas", "DejaVu Sans Mono"]
DISPLAY_WEIGHT, UI_WEIGHTS = 700, (400, 600)     # nie 500
DISPLAY_SPACING, UI_LETTER_SPACING = 97, 100     # Prozent; Display mit negativem Tracking
MOTION_MS = (150, 250)

#: Typo-Skala: Rolle -> (Schrift, Grösse px, Gewicht, Zeilenhöhe, Tracking em)
TYPE = {
    "display-xxl": ("display", 96, 700, 1.0, -0.03), "display-xl": ("display", 72, 700, 1.0, -0.03),
    "display-lg": ("display", 56, 700, 1.0, -0.02), "display-md": ("display", 40, 700, 1.05, -0.02),
    "display-sm": ("display", 32, 700, 1.1, -0.01), "title-lg": ("ui", 24, 600, 1.25, -0.01),
    "title-md": ("ui", 20, 600, 1.3, 0.0), "title-sm": ("ui", 16, 600, 1.4, 0.0),
    "body-lg": ("ui", 18, 400, 1.55, 0.0), "body": ("ui", 16, 400, 1.5, 0.0),
    "body-sm": ("ui", 14, 400, 1.5, 0.0), "label": ("ui", 14, 600, 1.2, 0.0),
    "code": ("mono", 14, 400, 1.5, 0.0), "caption": ("ui", 12, 400, 1.4, 0.01),
}

# --- App (Qt): Schlüssel von anakit_qt.T (blue* = der Orange-Akzent) -----------
APP_LIGHT = dict(
    bg=CANVAS, nav=CANVAS, card=CARD, text=INK, sec=BODY, ter=MUTE,
    line=HAIRLINE_SOLID, hair=HAIRLINE_SOLID, fill=SURFACE_BONE, fill2=CANVAS,
    seg=CARD, blue=PRIMARY, blue_hi=PRIMARY_DEEP, blue_soft=SURFACE_BONE, on_blue=ON_DARK,
    green=SUCCESS, green_soft="#e3f1ea", red=PRIMARY_DEEP, red_soft="#fbe3dc",
    amber="#8a5a00", amber_soft="#f6ecd6", flash="#fbe0d6",
    entry=CARD, shadow=0, dark=False)
APP_DARK = dict(
    bg=SURFACE_DEEP, nav=SURFACE_DEEP, card=SURFACE_DARK, text=ON_DARK, sec=STONE, ter=ASH,
    line=DIVIDER_DARK_SOLID, hair="#333333", fill="#2a2a2a", fill2="#111111",
    seg="#2a2a2a", blue=PRIMARY, blue_hi=HERO_GLOW, blue_soft="#2a2a2a", on_blue=ON_DARK,
    green="#3dbf85", green_soft="#0f2a1e", red=HERO_GLOW, red_soft="#3a1a12",
    amber="#e0a93b", amber_soft="#33280f", flash="#3a2016",
    entry="#111111", shadow=0, dark=True)

# --- Zeichnungen (Matplotlib) -------------------------------------------------
# Orange = das Hervorgehobene (Tangente, f'), Tinte = f, Charcoal = zweite Ableitung,
# Ash = Hilfslinien (Sekanten), Grün/Orange-rot = positiv/negativ.
PLOT_LIGHT = dict(
    dark=False, bg=CANVAS, fg=INK, muted=ASH, grid=HAIRLINE_SOLID, spine=HAIRLINE_SOLID,
    axis=CHARCOAL, f=INK, d1=PRIMARY, d2=CHARCOAL, sec=ASH, sec2=CHARCOAL,
    tan=PRIMARY, pt=INK, pos=SUCCESS, neg=PRIMARY_DEEP,
    hi=PRIMARY, lo=CHARCOAL, sat=HERO_GLOW, wen=HERO_PINK)
PLOT_DARK = dict(
    dark=True, bg=SURFACE_DEEP, fg=ON_DARK, muted=ASH, grid="#333333", spine=DIVIDER_DARK_SOLID,
    axis=STONE, f=ON_DARK, d1=HERO_GLOW, d2=STONE, sec=ASH, sec2=STONE,
    tan=HERO_GLOW, pt=ON_DARK, pos="#3dbf85", neg=HERO_GLOW,
    hi=HERO_GLOW, lo=STONE, sat=PRIMARY, wen=HERO_PINK)
PLOT_COLORS = [INK, PRIMARY, CHARCOAL, HERO_GLOW, BODY, STONE]

# --- Animationen (Manim): Felder von anim.Theme -------------------------------
ANIM_LIGHT = dict(
    background=CANVAS, text=INK, muted=MUTE, grid=HAIRLINE_SOLID,
    accent=INK, secant=ASH, tangent=PRIMARY, derivative=CHARCOAL,
    good=SUCCESS, bad=PRIMARY_DEEP, curved_left=CHARCOAL, curved_right=PRIMARY,
    hi=PRIMARY, lo=CHARCOAL, sat=HERO_GLOW, wen=HERO_PINK)
ANIM_DARK = dict(
    background=SURFACE_DEEP, text=ON_DARK, muted=ASH, grid="#333333",
    accent=ON_DARK, secant=ASH, tangent=HERO_GLOW, derivative=STONE,
    good="#3dbf85", bad=HERO_GLOW, curved_left=STONE, curved_right=HERO_GLOW,
    hi=HERO_GLOW, lo=STONE, sat=PRIMARY, wen=HERO_PINK)

# --- Mitgelieferte Schriften ----------------------------------------------------
FONT_DIR = Path(__file__).resolve().parent / "assets" / "fonts"


def font_files() -> list[Path]:
    """Die mitgelieferten TTF-Dateien (Bricolage Grotesque, Geist, JetBrains Mono)."""
    return sorted(FONT_DIR.glob("*.ttf"))


def register_mpl_fonts() -> bool:
    """Mitgelieferte Schriften bei Matplotlib anmelden (idempotent); True, wenn Geist bereitsteht."""
    try:
        import matplotlib.font_manager as fm
        have = {f.fname for f in fm.fontManager.ttflist}
        for path in font_files():
            if str(path) not in have:
                fm.fontManager.addfont(str(path))
        return any(f.name == "Geist" for f in fm.fontManager.ttflist)
    except Exception:
        return False


def register_qt_fonts() -> list[str]:
    """Mitgelieferte Schriften bei Qt anmelden (nach QApplication); gibt die Familien zurück."""
    from PySide6.QtGui import QFontDatabase
    families: list[str] = []
    for path in font_files():
        fid = QFontDatabase.addApplicationFont(str(path))
        if fid >= 0:
            families += QFontDatabase.applicationFontFamilies(fid)
    return sorted(set(families))


def pick_family(candidates, available, fallback):
    """Erste Familie aus `candidates`, die in `available` vorkommt (ohne Gross/Klein)."""
    have = {a.lower(): a for a in available}
    for name in candidates:
        if name.lower() in have:
            return have[name.lower()]
    return fallback
