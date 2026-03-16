"""Centralised constants for MarketCanvas-Env.

All magic numbers, default values, and configuration constants live here
so they can be tuned from a single place.
"""

from __future__ import annotations

# ── Canvas defaults ───────────────────────────────────────────────────────────

CANVAS_WIDTH: int = 800
CANVAS_HEIGHT: int = 600
CANVAS_BACKGROUND_COLOR: str = "#FFFFFF"

# ── Element defaults ──────────────────────────────────────────────────────────

DEFAULT_ELEMENT_X: float = 0.0
DEFAULT_ELEMENT_Y: float = 0.0
DEFAULT_ELEMENT_WIDTH: float = 100.0
DEFAULT_ELEMENT_HEIGHT: float = 50.0
DEFAULT_ELEMENT_Z_INDEX: int = 0
DEFAULT_ELEMENT_COLOR: str = "#FFFFFF"
DEFAULT_ELEMENT_OPACITY: float = 1.0
DEFAULT_ELEMENT_ROTATION: float = 0.0
DEFAULT_ELEMENT_BORDER_RADIUS: float = 0.0
DEFAULT_ELEMENT_BORDER_COLOR: str = ""
DEFAULT_ELEMENT_BORDER_WIDTH: float = 0.0
DEFAULT_ELEMENT_SHADOW_COLOR: str = ""
DEFAULT_ELEMENT_SHADOW_OFFSET_X: float = 2.0
DEFAULT_ELEMENT_SHADOW_OFFSET_Y: float = 2.0
DEFAULT_ELEMENT_SHADOW_BLUR: float = 4.0

# ── Text defaults ─────────────────────────────────────────────────────────────

DEFAULT_TEXT_CONTENT: str = "Hello"
DEFAULT_TEXT_FONT_SIZE: int = 24
DEFAULT_TEXT_COLOR: str = "#000000"
DEFAULT_TEXT_FONT_FAMILY: str = "sans"
DEFAULT_TEXT_ALIGN: str = "left"
DEFAULT_TEXT_FONT_WEIGHT: str = "normal"
DEFAULT_LABEL_COLOR: str = "#000000"

VALID_FONT_FAMILIES: list[str] = ["sans", "serif", "mono", "display"]
VALID_TEXT_ALIGNS: list[str] = ["left", "center", "right"]
VALID_FONT_WEIGHTS: list[str] = ["normal", "bold"]

# ── Environment ───────────────────────────────────────────────────────────────

DEFAULT_MAX_STEPS: int = 20

# ── Reward weights & thresholds ───────────────────────────────────────────────

REWARD_WEIGHTS: tuple[float, float, float, float, float, float] = (
    0.25, 0.15, 0.15, 0.05, 0.10, 0.30,
)
# (constraint, layout, contrast, grid, colorfulness, complexity) — must sum to 1.0

# Critical failure: after computing the weighted sum, multiply by the worst
# critical sub-score raised to this exponent.  If contrast=0 or layout=0,
# the entire reward is dragged toward -1.  Exponent < 1 makes moderate
# scores (0.5–0.8) survivable while making zeros devastating.
CRITICAL_PENALTY_EXPONENT: float = 2.0

# Critical scores below this threshold trigger a penalty multiplier.
# Scores above the threshold are not penalised.
CRITICAL_FAILURE_THRESHOLD: float = 0.4

# Sigmoid reward curve: maps raw [0,1] → [0,1] with a tunable midpoint
# and steepness.  Unlike a power curve, sigmoid preserves gradient signal
# at both ends rather than crushing low scores to flat zero.
#   sigmoid(x) = 1 / (1 + exp(-k * (x - midpoint)))
# Normalised so sigmoid(0)→0 and sigmoid(1)→1.
SIGMOID_STEEPNESS: float = 10.0
SIGMOID_MIDPOINT: float = 0.5

# Step penalty: small cost per action to discourage spamming.
STEP_PENALTY: float = 0.01

# Minimum element area (px²) to count in complexity scoring.
# Prevents inflating element_count with tiny invisible elements.
MIN_ELEMENT_AREA: float = 400.0  # 20×20 px

# Maximum distinct colours before palette penalty kicks in.
# Discourages chaotic rainbow layouts from exploiting CFN.
MAX_PALETTE_COLORS: int = 6

# Minimum font size to qualify as a "headline"
HEADLINE_MIN_FONT_SIZE: int = 20

# Score returned when a sub-scorer has nothing to evaluate
NEUTRAL_SCORE: float = 0.5

# Background layer detection: a shape is a "background" if it covers
# at least this fraction of the canvas area.
BACKGROUND_LAYER_AREA_THRESHOLD: float = 0.8

# WCAG AA contrast ratio thresholds
WCAG_CONTRAST_NORMAL: float = 4.5  # normal text (< 24pt)
WCAG_CONTRAST_LARGE: float = 3.0  # large text (>= 24pt or >= 18pt bold)
WCAG_LARGE_TEXT_FONT_SIZE: int = 24  # font size threshold for "large text"

# Fuzzy color matching: max Euclidean RGB distance to accept a match
COLOR_MATCH_DISTANCE_THRESHOLD: float = 100.0

# Named color exemplars for fuzzy matching
COLOR_NAME_EXEMPLARS: dict[str, list[str]] = {
    "red": ["#FF0000", "#CC0000", "#EE0000"],
    "blue": ["#0000FF", "#0000CC", "#0066FF", "#3366FF"],
    "green": ["#00FF00", "#00CC00", "#008000", "#00AA00"],
    "yellow": ["#FFFF00", "#FFD700", "#FFCC00", "#FFE000"],
    "orange": ["#FFA500", "#FF8C00", "#FF7F00"],
    "purple": ["#800080", "#9900CC", "#660099"],
    "black": ["#000000"],
    "white": ["#FFFFFF"],
}

# ── Grid / snap scoring ──────────────────────────────────────────────────────

GRID_CELL_SIZE: int = 20  # virtual grid cell size in pixels
GRID_SNAP_TOLERANCE: float = 3.0  # px — how close to a grid line counts as "snapped"
SPACING_TOLERANCE: float = 15.0  # px — how close spacing must be to count as "consistent"

# ── Layout refinements ────────────────────────────────────────────────────────

# Whitespace / margins: minimum edge padding for professional look
MARGIN_IDEAL: float = 30.0   # px — ideal minimum distance from content to canvas edge
MARGIN_MIN: float = 10.0     # px — below this is definitely too tight

# Alignment edges: tolerance for two elements to be considered "aligned"
ALIGNMENT_TOLERANCE: float = 5.0  # px

# Visual hierarchy: how much of the canvas height counts as "top zone"
# for headline prominence detection
HIERARCHY_TOP_ZONE_FRACTION: float = 0.4

# ── Colorfulness (Hasler & Süsstrunk) ─────────────────────────────────────────

# Designs with CFN in [CFN_LOW, CFN_HIGH] receive full marks.  Below CFN_LOW
# (too monotone) or above CFN_HIGH (too garish) the score tapers linearly to 0.
CFN_LOW: float = 15.0
CFN_HIGH: float = 90.0
# How far outside the range before the score reaches 0
CFN_TAPER: float = 25.0

# ── Design complexity ─────────────────────────────────────────────────────────

# Element count scoring: ramp from 0 at 0-1 elements to 1.0 at ELEMENT_COUNT_IDEAL.
# Stays at 1.0 up to ELEMENT_COUNT_MAX, then tapers back down to penalise clutter.
ELEMENT_COUNT_IDEAL: int = 5   # full score at this many content elements
ELEMENT_COUNT_MAX: int = 10    # start penalising above this
ELEMENT_COUNT_CLUTTER: int = 18  # score reaches 0 at this many

# Canvas coverage: fraction of canvas area covered by non-background content.
# Full score when coverage is in [COVERAGE_LOW, COVERAGE_HIGH].
COVERAGE_LOW: float = 0.20    # below this → too sparse
COVERAGE_HIGH: float = 0.80   # above this → too cluttered

# Number of distinct content element types (text, shape, image) → max 3
ELEMENT_TYPE_COUNT: int = 3

# ── Rendering ─────────────────────────────────────────────────────────────────

BUTTON_OUTLINE_COLOR: str = "#333333"
BUTTON_OUTLINE_WIDTH: int = 2

IMAGE_PLACEHOLDER_OUTLINE_COLOR: str = "#AAAAAA"
IMAGE_PLACEHOLDER_OUTLINE_WIDTH: int = 1
IMAGE_PLACEHOLDER_LABEL: str = "[IMG]"
IMAGE_PLACEHOLDER_LABEL_COLOR: str = "#888888"
IMAGE_PLACEHOLDER_LABEL_FONT_SIZE: int = 12

SHAPE_LABEL_FONT_SIZE: int = 16

GROUP_OUTLINE_COLOR: str = "#4A90D9"
GROUP_OUTLINE_WIDTH: int = 1
GROUP_OUTLINE_DASH: int = 6  # dash length (rendered as dotted rect)
GROUP_PADDING: float = 12.0  # px of inner padding around children

FONT_FAMILY_MAP: dict[str, str] = {
    "sans": "DejaVuSans.ttf",
    "serif": "DejaVuSerif.ttf",
    "mono": "DejaVuSansMono.ttf",
    "display": "DejaVuSans-Bold.ttf",
}

FONT_WEIGHT_MAP: dict[str, str] = {
    "normal": "",
    "bold": "-Bold",
}

FONT_BASE_DIR: str = "/usr/share/fonts/truetype/dejavu"
FONT_FALLBACK: str = "arial.ttf"

# ── UI Chrome (low-level action space) ────────────────────────────────────────

TOOLBAR_HEIGHT: int = 48
TOOLBAR_BG_COLOR: str = "#2B2B2B"
TOOLBAR_BUTTON_WIDTH: int = 80
TOOLBAR_BUTTON_HEIGHT: int = 36
TOOLBAR_BUTTON_BG: str = "#3C3C3C"
TOOLBAR_BUTTON_ACTIVE_BG: str = "#5A9BD5"
TOOLBAR_BUTTON_TEXT_COLOR: str = "#DDDDDD"
TOOLBAR_BUTTON_FONT_SIZE: int = 13
TOOLBAR_PADDING: int = 6

# Color palette shown in the toolbar
TOOLBAR_PALETTE: list[str] = [
    "#FFFFFF", "#000000", "#FF0000", "#00AA00", "#0066FF",
    "#FFD700", "#FF6600", "#9933CC", "#00CCCC", "#FF69B4",
]
TOOLBAR_SWATCH_SIZE: int = 24

# Selection handles
SELECTION_HANDLE_SIZE: int = 8
SELECTION_COLOR: str = "#5A9BD5"

# Default element sizes when placed via low-level click
DEFAULT_PLACED_WIDTH: float = 200.0
DEFAULT_PLACED_HEIGHT: float = 50.0
DEFAULT_PLACED_IMAGE_HEIGHT: float = 120.0

# ── Sample asset images ───────────────────────────────────────────────────────

import os as _os

ASSETS_DIR: str = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "assets")

SAMPLE_ASSETS: dict[str, str] = {
    "sunset": _os.path.join(ASSETS_DIR, "sunset_gradient.png"),
    "abstract_blue": _os.path.join(ASSETS_DIR, "abstract_blue.png"),
    "product_spotlight": _os.path.join(ASSETS_DIR, "product_spotlight.png"),
    "nature": _os.path.join(ASSETS_DIR, "nature_texture.png"),
}
