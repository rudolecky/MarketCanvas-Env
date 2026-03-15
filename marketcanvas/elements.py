"""Canvas element types: Text, Shape, Image, and Group."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from typing import Literal

from .constants import (
    DEFAULT_ELEMENT_BORDER_COLOR,
    DEFAULT_ELEMENT_BORDER_RADIUS,
    DEFAULT_ELEMENT_BORDER_WIDTH,
    DEFAULT_ELEMENT_COLOR,
    DEFAULT_ELEMENT_HEIGHT,
    DEFAULT_ELEMENT_OPACITY,
    DEFAULT_ELEMENT_ROTATION,
    DEFAULT_ELEMENT_SHADOW_BLUR,
    DEFAULT_ELEMENT_SHADOW_COLOR,
    DEFAULT_ELEMENT_SHADOW_OFFSET_X,
    DEFAULT_ELEMENT_SHADOW_OFFSET_Y,
    DEFAULT_ELEMENT_WIDTH,
    DEFAULT_ELEMENT_X,
    DEFAULT_ELEMENT_Y,
    DEFAULT_ELEMENT_Z_INDEX,
    DEFAULT_LABEL_COLOR,
    DEFAULT_TEXT_ALIGN,
    DEFAULT_TEXT_COLOR,
    DEFAULT_TEXT_CONTENT,
    DEFAULT_TEXT_FONT_FAMILY,
    DEFAULT_TEXT_FONT_SIZE,
    DEFAULT_TEXT_FONT_WEIGHT,
)


def _new_id() -> str:
    return uuid.uuid4().hex[:8]


@dataclass
class CanvasElement:
    """Base element on the canvas.

    All visual elements share these properties.  The new fields (opacity,
    rotation, border_*, shadow_*) initialise to no-op values so existing
    code and tests remain unchanged.
    """

    element_type: str
    x: float = DEFAULT_ELEMENT_X
    y: float = DEFAULT_ELEMENT_Y
    width: float = DEFAULT_ELEMENT_WIDTH
    height: float = DEFAULT_ELEMENT_HEIGHT
    z_index: int = DEFAULT_ELEMENT_Z_INDEX
    color: str = DEFAULT_ELEMENT_COLOR
    id: str = field(default_factory=_new_id)

    # ── Visual properties ─────────────────────────────────────────────────
    opacity: float = DEFAULT_ELEMENT_OPACITY
    rotation: float = DEFAULT_ELEMENT_ROTATION
    border_radius: float = DEFAULT_ELEMENT_BORDER_RADIUS
    border_color: str = DEFAULT_ELEMENT_BORDER_COLOR
    border_width: float = DEFAULT_ELEMENT_BORDER_WIDTH
    shadow_color: str = DEFAULT_ELEMENT_SHADOW_COLOR
    shadow_offset_x: float = DEFAULT_ELEMENT_SHADOW_OFFSET_X
    shadow_offset_y: float = DEFAULT_ELEMENT_SHADOW_OFFSET_Y
    shadow_blur: float = DEFAULT_ELEMENT_SHADOW_BLUR

    # ── Group membership ──────────────────────────────────────────────────
    group_id: str = ""

    def to_dict(self) -> dict:
        """Serialise all fields to a JSON-compatible dict."""
        return asdict(self)

    def overlaps(self, other: CanvasElement) -> bool:
        """Check if this element's bounding box overlaps another's."""
        return not (
            self.x + self.width <= other.x
            or other.x + other.width <= self.x
            or self.y + self.height <= other.y
            or other.y + other.height <= self.y
        )

    def center(self) -> tuple[float, float]:
        """Return the (cx, cy) center point of this element."""
        return (self.x + self.width / 2, self.y + self.height / 2)

    @property
    def has_border(self) -> bool:
        """True if a visible border is configured."""
        return bool(self.border_color) and self.border_width > 0

    @property
    def has_shadow(self) -> bool:
        """True if a drop shadow is configured."""
        return bool(self.shadow_color)


@dataclass
class TextElement(CanvasElement):
    """A text label / heading."""

    element_type: str = "text"
    content: str = DEFAULT_TEXT_CONTENT
    font_size: int = DEFAULT_TEXT_FONT_SIZE
    text_color: str = DEFAULT_TEXT_COLOR
    font_family: str = DEFAULT_TEXT_FONT_FAMILY
    text_align: str = DEFAULT_TEXT_ALIGN
    font_weight: str = DEFAULT_TEXT_FONT_WEIGHT


@dataclass
class ShapeElement(CanvasElement):
    """A rectangle or button shape."""

    element_type: str = "shape"
    shape_type: Literal["rectangle", "button"] = "rectangle"
    label: str = ""  # optional text label inside the shape
    label_color: str = DEFAULT_LABEL_COLOR


@dataclass
class ImageElement(CanvasElement):
    """An image placeholder (represented as a colored bounding box)."""

    element_type: str = "image"
    src: str = ""  # URL or path (unused in sim — we just draw the color fill)


@dataclass
class GroupElement(CanvasElement):
    """A frame / group container that holds child element IDs.

    The group's bounding box is auto-computed from its children when
    ``recompute_bounds()`` is called.  Moving the group offsets all
    children by the same delta.
    """

    element_type: str = "group"
    children: list[str] = field(default_factory=list)
    name: str = ""  # optional human-readable label like "Header Section"

    def to_dict(self) -> dict:
        """Serialise group and its children list to a dict."""
        d = asdict(self)
        return d


# ── Factory ──────────────────────────────────────────────────────────────────


def create_element(element_type: str, **kwargs) -> CanvasElement:
    """Create a canvas element by type string."""
    registry = {
        "text": TextElement,
        "shape": ShapeElement,
        "image": ImageElement,
        "group": GroupElement,
    }
    cls = registry.get(element_type)
    if cls is None:
        raise ValueError(
            f"Unknown element type '{element_type}'. "
            f"Choose from: {list(registry.keys())}"
        )
    return cls(**kwargs)
