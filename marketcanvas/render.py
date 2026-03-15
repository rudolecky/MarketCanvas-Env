"""Render the canvas to a PIL Image (and optionally save as PNG)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFilter, ImageFont

if TYPE_CHECKING:
    from .canvas import Canvas

from .constants import (
    BUTTON_OUTLINE_COLOR,
    BUTTON_OUTLINE_WIDTH,
    FONT_BASE_DIR,
    FONT_FALLBACK,
    FONT_FAMILY_MAP,
    FONT_WEIGHT_MAP,
    GROUP_OUTLINE_COLOR,
    GROUP_OUTLINE_WIDTH,
    IMAGE_PLACEHOLDER_LABEL,
    IMAGE_PLACEHOLDER_LABEL_COLOR,
    IMAGE_PLACEHOLDER_LABEL_FONT_SIZE,
    IMAGE_PLACEHOLDER_OUTLINE_COLOR,
    IMAGE_PLACEHOLDER_OUTLINE_WIDTH,
    SHAPE_LABEL_FONT_SIZE,
)
from .elements import (
    CanvasElement,
    GroupElement,
    ImageElement,
    ShapeElement,
    TextElement,
)


def measure_text(text_elem: TextElement) -> tuple[int, int]:
    """Measure the rendered pixel dimensions of a TextElement's content.

    Returns (width, height) in pixels.  Used by the reward function to
    detect text clipping — when rendered text overflows the element's
    bounding box or the canvas.
    """
    font = _get_font(text_elem.font_family, text_elem.font_weight, text_elem.font_size)
    bbox = _dummy_draw.textbbox((0, 0), text_elem.content, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


# Shared 1×1 image for text measurement (avoids allocation per call)
_dummy_image = Image.new("RGB", (1, 1))
_dummy_draw = ImageDraw.Draw(_dummy_image)


def render_to_image(canvas: Canvas) -> Image.Image:
    """Render the canvas to an RGB PIL Image."""
    img = Image.new("RGBA", (canvas.width, canvas.height), canvas.background_color)

    for elem in canvas.elements:  # z-sorted
        if isinstance(elem, GroupElement):
            _draw_group_outline(img, elem)
        elif isinstance(elem, ShapeElement):
            _draw_shape(img, elem)
        elif isinstance(elem, ImageElement):
            _draw_image_placeholder(img, elem)
        elif isinstance(elem, TextElement):
            _draw_text(img, elem)

    return img.convert("RGB")


def save_png(canvas: Canvas, path: str | Path) -> Path:
    """Render and save canvas as a PNG file."""
    path = Path(path)
    img = render_to_image(canvas)
    img.save(path)
    return path


# ── Drawing helpers ───────────────────────────────────────────────────────────


def _draw_shape(target: Image.Image, elem: ShapeElement) -> None:
    """Draw a shape with optional border_radius, border, shadow, and opacity."""
    w, h = int(elem.width), int(elem.height)
    if w <= 0 or h <= 0:
        return

    # Create a layer for this element (supports opacity)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    radius = int(elem.border_radius)

    # Shadow (drawn first, behind the shape, on the target)
    if elem.has_shadow:
        _draw_shadow(target, elem)

    # Fill
    if radius > 0:
        draw.rounded_rectangle([0, 0, w, h], radius=radius, fill=elem.color)
    else:
        draw.rectangle([0, 0, w, h], fill=elem.color)

    # Border
    if elem.has_border:
        bw = int(elem.border_width)
        if radius > 0:
            draw.rounded_rectangle(
                [0, 0, w, h], radius=radius,
                outline=elem.border_color, width=bw,
            )
        else:
            draw.rectangle([0, 0, w, h], outline=elem.border_color, width=bw)
    elif elem.shape_type == "button":
        if radius > 0:
            draw.rounded_rectangle(
                [0, 0, w, h], radius=radius,
                outline=BUTTON_OUTLINE_COLOR, width=BUTTON_OUTLINE_WIDTH,
            )
        else:
            draw.rectangle(
                [0, 0, w, h],
                outline=BUTTON_OUTLINE_COLOR, width=BUTTON_OUTLINE_WIDTH,
            )

    # Label
    if elem.label:
        font = _get_font("sans", "normal", SHAPE_LABEL_FONT_SIZE)
        _draw_centered_text_on_layer(draw, w, h, elem.label, font, elem.label_color)

    _composite_layer(target, layer, elem)


def _draw_image_placeholder(target: Image.Image, elem: ImageElement) -> None:
    w, h = int(elem.width), int(elem.height)
    if w <= 0 or h <= 0:
        return

    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    # Try to load a real image from src
    src_img = _load_src_image(elem.src, w, h)
    if src_img is not None:
        layer.paste(src_img, (0, 0))
        # Apply border radius by masking
        radius = int(elem.border_radius)
        if radius > 0:
            mask = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask).rounded_rectangle(
                [0, 0, w, h], radius=radius, fill=255,
            )
            layer.putalpha(mask)
    else:
        # Fallback: colored placeholder box
        draw = ImageDraw.Draw(layer)
        radius = int(elem.border_radius)
        if radius > 0:
            draw.rounded_rectangle(
                [0, 0, w, h], radius=radius, fill=elem.color,
                outline=IMAGE_PLACEHOLDER_OUTLINE_COLOR,
                width=IMAGE_PLACEHOLDER_OUTLINE_WIDTH,
            )
        else:
            draw.rectangle(
                [0, 0, w, h], fill=elem.color,
                outline=IMAGE_PLACEHOLDER_OUTLINE_COLOR,
                width=IMAGE_PLACEHOLDER_OUTLINE_WIDTH,
            )
        font = _get_font("sans", "normal", IMAGE_PLACEHOLDER_LABEL_FONT_SIZE)
        _draw_centered_text_on_layer(
            draw, w, h, IMAGE_PLACEHOLDER_LABEL, font,
            IMAGE_PLACEHOLDER_LABEL_COLOR,
        )

    _composite_layer(target, layer, elem)


def _draw_text(target: Image.Image, elem: TextElement) -> None:
    font = _get_font(elem.font_family, elem.font_weight, elem.font_size)

    # Measure text — bbox may have non-zero origin (e.g. y0=9 for ascender offset)
    dummy = ImageDraw.Draw(target)
    bbox = dummy.textbbox((0, 0), elem.content, font=font)
    x0, y0, x1, y1 = bbox
    tw, th = x1 - x0, y1 - y0

    # Create a layer sized to the actual glyph extent
    layer = Image.new("RGBA", (max(tw + 4, 1), max(th + 4, 1)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    # Shadow
    if elem.has_shadow:
        _draw_shadow(target, elem)

    # Text alignment within the element's bounding box
    if elem.text_align == "center":
        tx = max(0, (int(elem.width) - tw) // 2)
    elif elem.text_align == "right":
        tx = max(0, int(elem.width) - tw)
    else:
        tx = 0

    # Draw at (-x0, -y0) so glyphs start at (0, 0) in the layer
    draw.text((-x0, -y0), elem.content, fill=elem.text_color, font=font)

    # Paste at aligned position
    _composite_layer(target, layer, elem, x_offset=tx)


def _draw_group_outline(target: Image.Image, elem: GroupElement) -> None:
    """Draw a dashed outline around the group's bounding box (for debugging)."""
    draw = ImageDraw.Draw(target, "RGBA")
    x1, y1 = int(elem.x), int(elem.y)
    x2, y2 = int(elem.x + elem.width), int(elem.y + elem.height)
    # Simple dashed rectangle using line segments
    color = GROUP_OUTLINE_COLOR
    w = GROUP_OUTLINE_WIDTH
    for side in [
        [(x1, y1), (x2, y1)],
        [(x2, y1), (x2, y2)],
        [(x2, y2), (x1, y2)],
        [(x1, y2), (x1, y1)],
    ]:
        draw.line(side, fill=color, width=w)


# ── Compositing ───────────────────────────────────────────────────────────────


def _composite_layer(
    target: Image.Image,
    layer: Image.Image,
    elem: CanvasElement,
    x_offset: int = 0,
) -> None:
    """Paste *layer* onto *target* at (elem.x, elem.y) with opacity and rotation."""
    if elem.rotation != 0.0:
        layer = layer.rotate(-elem.rotation, expand=True, resample=Image.BICUBIC)

    if elem.opacity < 1.0:
        # Scale the alpha channel by opacity
        alpha = layer.split()[3]
        alpha = alpha.point(lambda p: int(p * elem.opacity))
        layer.putalpha(alpha)

    target.paste(layer, (int(elem.x) + x_offset, int(elem.y)), mask=layer)


def _draw_shadow(target: Image.Image, elem: CanvasElement) -> None:
    """Draw a simple drop shadow behind an element."""
    w, h = int(elem.width), int(elem.height)
    shadow = Image.new("RGBA", (w + 20, h + 20), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rectangle([10, 10, w + 10, h + 10], fill=elem.shadow_color)
    blur = max(1, int(elem.shadow_blur))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=blur))
    sx = int(elem.x + elem.shadow_offset_x - 10)
    sy = int(elem.y + elem.shadow_offset_y - 10)
    target.paste(shadow, (sx, sy), mask=shadow)


def _draw_centered_text_on_layer(
    draw: ImageDraw.ImageDraw,
    layer_w: int,
    layer_h: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: str,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    x0, y0, x1, y1 = bbox
    tw, th = x1 - x0, y1 - y0
    tx = (layer_w - tw) / 2 - x0
    ty = (layer_h - th) / 2 - y0
    draw.text((tx, ty), text, fill=fill, font=font)


# ── Image loading ─────────────────────────────────────────────────────────────

_image_cache: dict[tuple[str, int, int], Image.Image] = {}


def _load_src_image(src: str, w: int, h: int) -> Image.Image | None:
    """Load an image from *src* path, resize to (w, h), and cache.

    Returns None if src is empty or the file doesn't exist.
    Images are resized to cover the element bbox (crop to fill).
    """
    if not src:
        return None

    # Resolve relative paths from the project root
    import os
    if not os.path.isabs(src):
        from .constants import ASSETS_DIR
        candidate = os.path.join(ASSETS_DIR, src)
        if os.path.exists(candidate):
            src = candidate

    key = (src, w, h)
    if key in _image_cache:
        return _image_cache[key]

    try:
        img = Image.open(src).convert("RGBA")
    except (OSError, IOError):
        return None

    # Crop-to-fill: resize so the smaller dimension matches, then center-crop
    src_w, src_h = img.size
    scale = max(w / src_w, h / src_h)
    new_w, new_h = int(src_w * scale), int(src_h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)

    # Center crop
    left = (new_w - w) // 2
    top = (new_h - h) // 2
    img = img.crop((left, top, left + w, top + h))

    _image_cache[key] = img
    return img


def sample_rendered_color(
    canvas,
    x: int,
    y: int,
    rendered: Image.Image | None = None,
) -> str:
    """Sample the rendered pixel color at canvas coords (x, y).

    If *rendered* is provided, it is used directly (avoids re-rendering
    when multiple samples are needed from the same canvas state).
    Otherwise the canvas is rendered on the fly.
    """
    if rendered is None:
        rendered = render_to_image(canvas)
    x = max(0, min(x, rendered.width - 1))
    y = max(0, min(y, rendered.height - 1))
    r, g, b = rendered.getpixel((x, y))[:3]
    return f"#{r:02X}{g:02X}{b:02X}"


# ── Font loading ──────────────────────────────────────────────────────────────

_font_cache: dict[tuple[str, str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _get_font(
    family: str = "sans",
    weight: str = "normal",
    size: int = 24,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a font by family + weight, with caching and fallback."""
    key = (family, weight, size)
    if key in _font_cache:
        return _font_cache[key]

    font = _load_font(family, weight, size)
    _font_cache[key] = font
    return font


def _load_font(family: str, weight: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Attempt to load the requested font, with graceful fallback."""
    # Strategy 1: map family+weight to a DejaVu file
    base_name = FONT_FAMILY_MAP.get(family, FONT_FAMILY_MAP["sans"])
    if weight == "bold" and "Bold" not in base_name:
        # Try the bold variant
        bold_name = base_name.replace(".ttf", "-Bold.ttf")
        bold_path = os.path.join(FONT_BASE_DIR, bold_name)
        if os.path.exists(bold_path):
            try:
                return ImageFont.truetype(bold_path, size)
            except (OSError, IOError):
                pass

    # Strategy 2: base family file
    family_path = os.path.join(FONT_BASE_DIR, base_name)
    try:
        return ImageFont.truetype(family_path, size)
    except (OSError, IOError):
        pass

    # Strategy 3: fallback font
    try:
        return ImageFont.truetype(FONT_FALLBACK, size)
    except (OSError, IOError):
        return ImageFont.load_default()
