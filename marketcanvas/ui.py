"""UI Chrome for the low-level (computer-use) action space.

Defines the toolbar layout, button hit regions, colour palette, and
selection state.  The UI is rendered as a strip above the canvas,
producing a composite image (800 × 648) that the VLM agent sees.

Toolbar layout (left → right):
  [Select] [Text] [Shape] [Image]  [color swatches]  [Submit]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from PIL import Image, ImageDraw

from .constants import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    DEFAULT_PLACED_HEIGHT,
    DEFAULT_PLACED_IMAGE_HEIGHT,
    DEFAULT_PLACED_WIDTH,
    SELECTION_COLOR,
    SELECTION_HANDLE_SIZE,
    TOOLBAR_BG_COLOR,
    TOOLBAR_BUTTON_ACTIVE_BG,
    TOOLBAR_BUTTON_BG,
    TOOLBAR_BUTTON_FONT_SIZE,
    TOOLBAR_BUTTON_HEIGHT,
    TOOLBAR_BUTTON_TEXT_COLOR,
    TOOLBAR_BUTTON_WIDTH,
    TOOLBAR_HEIGHT,
    TOOLBAR_PADDING,
    TOOLBAR_PALETTE,
    TOOLBAR_SWATCH_SIZE,
)
from .render import _get_font


# ── Toolbar button definitions ────────────────────────────────────────────────

ToolName = Literal["select", "text", "shape", "image", "submit"]


@dataclass
class ToolbarButton:
    """A clickable button in the toolbar."""

    name: ToolName
    label: str
    x: int
    y: int
    width: int = TOOLBAR_BUTTON_WIDTH
    height: int = TOOLBAR_BUTTON_HEIGHT

    def contains(self, px: int, py: int) -> bool:
        """Check if pixel (px, py) is inside this button."""
        return (self.x <= px < self.x + self.width
                and self.y <= py < self.y + self.height)


def _build_buttons() -> list[ToolbarButton]:
    """Create the toolbar button layout."""
    pad = TOOLBAR_PADDING
    bw = TOOLBAR_BUTTON_WIDTH
    y = pad
    buttons = []
    tools = [("select", "Select"), ("text", "Text"),
             ("shape", "Shape"), ("image", "Image")]
    for i, (name, label) in enumerate(tools):
        buttons.append(ToolbarButton(
            name=name, label=label,
            x=pad + i * (bw + pad), y=y,
        ))
    # Submit button on the far right
    buttons.append(ToolbarButton(
        name="submit", label="Submit",
        x=CANVAS_WIDTH - bw - pad, y=y,
    ))
    return buttons


TOOLBAR_BUTTONS: list[ToolbarButton] = _build_buttons()

# Color swatches start after the tool buttons
_SWATCH_START_X = TOOLBAR_PADDING + 4 * (TOOLBAR_BUTTON_WIDTH + TOOLBAR_PADDING) + 20
_SWATCH_Y = (TOOLBAR_HEIGHT - TOOLBAR_SWATCH_SIZE) // 2


@dataclass
class ColorSwatch:
    """A clickable colour swatch in the toolbar palette."""

    color: str
    x: int
    y: int
    size: int = TOOLBAR_SWATCH_SIZE

    def contains(self, px: int, py: int) -> bool:
        """Check if pixel (px, py) is inside this swatch."""
        return (self.x <= px < self.x + self.size
                and self.y <= py < self.y + self.size)


TOOLBAR_SWATCHES: list[ColorSwatch] = [
    ColorSwatch(
        color=c,
        x=_SWATCH_START_X + i * (TOOLBAR_SWATCH_SIZE + 4),
        y=_SWATCH_Y,
    )
    for i, c in enumerate(TOOLBAR_PALETTE)
]


# ── UI State ──────────────────────────────────────────────────────────────────


@dataclass
class UIState:
    """Mutable state for the low-level interaction model."""

    active_tool: ToolName = "select"
    selected_element_id: str = ""
    cursor_x: int = 0
    cursor_y: int = 0  # in full-image coords (toolbar + canvas)
    active_color: str = "#000000"

    def canvas_coords(self) -> tuple[int, int]:
        """Convert full-image coords to canvas-local coords."""
        return self.cursor_x, self.cursor_y - TOOLBAR_HEIGHT

    def cursor_on_canvas(self) -> bool:
        """True if the cursor is in the canvas area (below the toolbar)."""
        return self.cursor_y >= TOOLBAR_HEIGHT

    def to_dict(self) -> dict:
        """Serialise UI state for the observation."""
        return {
            "active_tool": self.active_tool,
            "selected_element_id": self.selected_element_id,
            "cursor_x": self.cursor_x,
            "cursor_y": self.cursor_y,
            "active_color": self.active_color,
        }


# ── Hit testing ───────────────────────────────────────────────────────────────


@dataclass
class HitResult:
    """Result of a hit-test at a given pixel coordinate."""

    target: str  # "toolbar_button", "swatch", "element", "canvas", "none"
    button: ToolbarButton | None = None
    swatch: ColorSwatch | None = None
    element_id: str = ""


def hit_test(x: int, y: int, canvas) -> HitResult:
    """Determine what is at pixel (x, y) in the full composite image."""
    # Toolbar region
    if y < TOOLBAR_HEIGHT:
        for btn in TOOLBAR_BUTTONS:
            if btn.contains(x, y):
                return HitResult(target="toolbar_button", button=btn)
        for sw in TOOLBAR_SWATCHES:
            if sw.contains(x, y):
                return HitResult(target="swatch", swatch=sw)
        return HitResult(target="none")

    # Canvas region — convert to canvas-local coords
    cx, cy = x, y - TOOLBAR_HEIGHT
    if cx < 0 or cx >= CANVAS_WIDTH or cy < 0 or cy >= CANVAS_HEIGHT:
        return HitResult(target="none")

    # Check elements in reverse z-order (top-most first)
    for elem in reversed(canvas.elements):
        if (elem.x <= cx <= elem.x + elem.width
                and elem.y <= cy <= elem.y + elem.height):
            return HitResult(target="element", element_id=elem.id)

    return HitResult(target="canvas")


# ── UI Rendering ──────────────────────────────────────────────────────────────


def render_toolbar(ui_state: UIState) -> Image.Image:
    """Render the toolbar strip as an RGBA image (CANVAS_WIDTH × TOOLBAR_HEIGHT)."""
    img = Image.new("RGBA", (CANVAS_WIDTH, TOOLBAR_HEIGHT), TOOLBAR_BG_COLOR)
    draw = ImageDraw.Draw(img)
    font = _get_font("sans", "normal", TOOLBAR_BUTTON_FONT_SIZE)

    # Buttons
    for btn in TOOLBAR_BUTTONS:
        bg = TOOLBAR_BUTTON_ACTIVE_BG if btn.name == ui_state.active_tool else TOOLBAR_BUTTON_BG
        draw.rounded_rectangle(
            [btn.x, btn.y, btn.x + btn.width, btn.y + btn.height],
            radius=4, fill=bg,
        )
        # Center label
        bbox = draw.textbbox((0, 0), btn.label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = btn.x + (btn.width - tw) // 2
        ty = btn.y + (btn.height - th) // 2
        draw.text((tx, ty), btn.label, fill=TOOLBAR_BUTTON_TEXT_COLOR, font=font)

    # Color swatches
    for sw in TOOLBAR_SWATCHES:
        draw.rectangle(
            [sw.x, sw.y, sw.x + sw.size, sw.y + sw.size],
            fill=sw.color, outline="#555555", width=1,
        )
        # Highlight active color
        if sw.color == ui_state.active_color:
            draw.rectangle(
                [sw.x - 2, sw.y - 2, sw.x + sw.size + 2, sw.y + sw.size + 2],
                outline=SELECTION_COLOR, width=2,
            )

    return img


def render_selection_overlay(canvas, ui_state: UIState) -> Image.Image | None:
    """Render selection handles around the selected element.

    Returns an RGBA overlay the size of the canvas, or None if nothing selected.
    """
    if not ui_state.selected_element_id:
        return None
    elem = canvas.get_element(ui_state.selected_element_id)
    if elem is None:
        return None

    overlay = Image.new("RGBA", (CANVAS_WIDTH, CANVAS_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    x, y = int(elem.x), int(elem.y)
    w, h = int(elem.width), int(elem.height)
    hs = SELECTION_HANDLE_SIZE

    # Dashed selection border
    draw.rectangle([x, y, x + w, y + h], outline=SELECTION_COLOR, width=2)

    # Corner handles
    for hx, hy in [(x, y), (x + w - hs, y), (x, y + h - hs), (x + w - hs, y + h - hs)]:
        draw.rectangle([hx, hy, hx + hs, hy + hs], fill=SELECTION_COLOR)

    return overlay


def render_cursor(img: Image.Image, ui_state: UIState) -> None:
    """Draw a small crosshair cursor on the composite image (in-place)."""
    draw = ImageDraw.Draw(img)
    cx, cy = ui_state.cursor_x, ui_state.cursor_y
    size = 8
    draw.line([(cx - size, cy), (cx + size, cy)], fill="#FF0000", width=2)
    draw.line([(cx, cy - size), (cx, cy + size)], fill="#FF0000", width=2)
