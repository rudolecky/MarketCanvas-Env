"""Template system: pre-populated canvases for common design tasks.

Templates emulate how real tools (Canva, Figma) work — most users start
from a template and *edit*, rather than building from a blank canvas.
This is important for RL training because editing templates is a
distinct (and more common) skill than creating from scratch.

All templates produce an 800×600 canvas to match the environment's
fixed resolution.
"""

from __future__ import annotations

from .canvas import Canvas
from .constants import CANVAS_WIDTH, CANVAS_HEIGHT, SAMPLE_ASSETS


# ── Template registry ─────────────────────────────────────────────────────────


def _build_sale_banner() -> Canvas:
    """A sale banner with placeholder headline, subtitle, and CTA."""
    c = Canvas(width=CANVAS_WIDTH, height=CANVAS_HEIGHT, background_color="#1A1A2E")
    c.add_element(
        "text", content="HEADLINE HERE", font_size=48, font_weight="bold",
        text_color="#FFFFFF", x=175, y=120, width=450, height=60,
        font_family="sans", text_align="center",
    )
    c.add_element(
        "text", content="Subtext goes here", font_size=20,
        text_color="#CCCCCC", x=225, y=220, width=350, height=40,
        font_family="sans", text_align="center",
    )
    c.add_element(
        "shape", shape_type="button", color="#FFD700",
        label="SHOP NOW", label_color="#000000",
        x=300, y=340, width=200, height=55,
        border_radius=6.0,
    )
    return c


def _build_social_post() -> Canvas:
    """A social-media style post with image area, title, and footer."""
    c = Canvas(width=CANVAS_WIDTH, height=CANVAS_HEIGHT, background_color="#FFFFFF")
    # Hero image area
    c.add_element(
        "image", x=0, y=0, width=800, height=380,
        color="#E8E8E8", src=SAMPLE_ASSETS["sunset"],
    )
    # Title
    c.add_element(
        "text", content="Your Title", font_size=36, font_weight="bold",
        text_color="#222222", x=40, y=400, width=720, height=50,
        font_family="sans", text_align="left",
    )
    # Body text
    c.add_element(
        "text", content="Add a description here", font_size=18,
        text_color="#666666", x=40, y=465, width=720, height=35,
        font_family="sans", text_align="left",
    )
    # Brand footer bar
    c.add_element(
        "shape", shape_type="rectangle", color="#111111",
        x=0, y=555, width=800, height=45,
    )
    c.add_element(
        "text", content="@yourbrand", font_size=16,
        text_color="#FFFFFF", x=340, y=565, width=160, height=25,
        font_family="mono", text_align="center",
    )
    return c


def _build_presentation_slide() -> Canvas:
    """A presentation title slide with heading, subtitle, and accent bar."""
    c = Canvas(width=CANVAS_WIDTH, height=CANVAS_HEIGHT, background_color="#FAFAFA")
    # Accent bar on the left
    c.add_element(
        "shape", shape_type="rectangle", color="#2563EB",
        x=0, y=0, width=8, height=600,
    )
    # Title
    c.add_element(
        "text", content="Presentation Title", font_size=48, font_weight="bold",
        text_color="#111111", x=60, y=220, width=680, height=70,
        font_family="sans", text_align="left",
    )
    # Subtitle
    c.add_element(
        "text", content="Speaker Name  |  Date", font_size=22,
        text_color="#666666", x=60, y=310, width=500, height=40,
        font_family="sans", text_align="left",
    )
    # Decorative shape
    c.add_element(
        "shape", shape_type="rectangle", color="#2563EB",
        x=620, y=440, width=140, height=140,
        border_radius=16.0, opacity=0.15,
    )
    return c


def _build_youtube_thumbnail() -> Canvas:
    """A YouTube thumbnail with big text overlay and background image area."""
    c = Canvas(width=CANVAS_WIDTH, height=CANVAS_HEIGHT, background_color="#000000")
    # Background image placeholder
    c.add_element(
        "image", x=0, y=0, width=800, height=600,
        color="#333333", src=SAMPLE_ASSETS["abstract_blue"],
    )
    # Big overlay text
    c.add_element(
        "text", content="BIG TEXT", font_size=72, font_weight="bold",
        text_color="#FFFFFF", x=60, y=200, width=600, height=100,
        font_family="display", text_align="left",
        shadow_color="#000000", shadow_offset_x=3.0, shadow_offset_y=3.0,
        shadow_blur=6.0,
    )
    # CTA pill
    c.add_element(
        "shape", shape_type="button", color="#FF0000",
        label="WATCH NOW", label_color="#FFFFFF",
        x=60, y=340, width=200, height=50,
        border_radius=25.0,
    )
    return c


_TEMPLATE_REGISTRY: dict[str, callable] = {
    "sale_banner": _build_sale_banner,
    "social_post": _build_social_post,
    "presentation_slide": _build_presentation_slide,
    "youtube_thumbnail": _build_youtube_thumbnail,
}


# ── Public API ────────────────────────────────────────────────────────────────


def create_canvas_from_template(template_name: str) -> Canvas:
    """Create a pre-populated canvas from a named template.

    Parameters
    ----------
    template_name : str
        One of the keys in the template registry.

    Raises
    ------
    ValueError if the template name is not recognised.
    """
    builder = _TEMPLATE_REGISTRY.get(template_name)
    if builder is None:
        raise ValueError(
            f"Unknown template '{template_name}'. "
            f"Choose from: {sorted(_TEMPLATE_REGISTRY.keys())}"
        )
    return builder()


def list_templates() -> list[str]:
    """Return all available template names."""
    return sorted(_TEMPLATE_REGISTRY.keys())
