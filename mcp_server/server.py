"""MCP Server for MarketCanvas-Env.

Exposes the environment as a set of tools that any MCP-compatible LLM
client (e.g. Claude Desktop) can call via standard tool-use.

Two interaction modes:
  - High-level: individual semantic tools (add_text, move_element, etc.)
  - Low-level:  computer-use tools (mouse_move, click, drag, type)

Run with:
    python -m mcp_server.server
"""

from __future__ import annotations

import base64
import io
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server.fastmcp import FastMCP

from marketcanvas.env import MarketCanvasEnv
from marketcanvas.render import render_to_image
from marketcanvas.templates import list_templates

# ── Server setup ──────────────────────────────────────────────────────────────

mcp = FastMCP("MarketCanvas-Env", instructions=(
    "A 2D design canvas environment (800×600) for designing marketing "
    "assets. You can interact in two modes:\n"
    "1) HIGH-LEVEL: Use semantic tools like add_text, add_shape, "
    "   move_element, etc.\n"
    "2) LOW-LEVEL: Use computer-use tools (mouse_move, mouse_click, "
    "   mouse_drag, keyboard_type) to interact with the visual UI.\n\n"
    "Start by calling reset_canvas with a design prompt. Use "
    "get_canvas_state to see the current elements. Use "
    "get_canvas_image to see a rendered screenshot. Call submit_design "
    "when finished to get your reward score."
))

_env: MarketCanvasEnv | None = None


def _ensure_env(mode: str = "high_level") -> MarketCanvasEnv:
    global _env
    if _env is None:
        _env = MarketCanvasEnv(action_mode=mode)
    return _env


def _step_result(obs, reward, terminated, truncated, info) -> str:
    """Format a step result as JSON."""
    result = {
        "action_result": info.get("action_result", ""),
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "step": obs["step"],
        "element_count": obs["semantic"]["spatial"]["total_elements"],
    }
    if terminated or truncated:
        result["reward_breakdown"] = info.get("reward_breakdown")
    return json.dumps(result, indent=2)


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════


@mcp.tool()
def reset_canvas(
    prompt: str = "Create a marketing banner.",
    template: str = "",
    mode: str = "high_level",
) -> str:
    """Reset the canvas and start a new design episode.

    Parameters
    ----------
    prompt : str
        The target design brief, e.g. "Create a Summer Sale banner with
        a headline, a yellow CTA button, and good contrast".
    template : str
        Optional. Start from a pre-populated template. Available:
        "sale_banner", "social_post", "presentation_slide",
        "youtube_thumbnail".
    mode : str
        "high_level" for semantic tools, "low_level" for computer-use
        (mouse/keyboard) tools with a visual toolbar.
    """
    global _env
    _env = MarketCanvasEnv(action_mode=mode, render_mode="rgb_array")

    opts: dict = {"prompt": prompt}
    if template:
        opts["template"] = template

    obs, _ = _env.reset(options=opts)
    return json.dumps({
        "status": "Canvas reset",
        "mode": mode,
        "prompt": prompt,
        "template": template or "(blank)",
        "canvas_size": f"{_env.canvas_width}x{_env.canvas_height}",
        "element_count": len(obs["semantic"]["elements"]),
        "max_steps": obs["max_steps"],
    }, indent=2)


@mcp.tool()
def list_available_templates() -> str:
    """List all available pre-populated design templates."""
    return json.dumps(list_templates(), indent=2)


# ══════════════════════════════════════════════════════════════════════════════
#  OBSERVATION TOOLS
# ══════════════════════════════════════════════════════════════════════════════


@mcp.tool()
def get_canvas_state() -> str:
    """Get the current semantic state of the canvas as structured JSON.

    Returns all elements with their properties, spatial relationships
    (which elements overlap), group hierarchy, and UI state (if in
    low-level mode).
    """
    env = _ensure_env()
    try:
        obs = env._obs()
        return json.dumps(obs, indent=2)
    except RuntimeError as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def get_canvas_image() -> str:
    """Get a rendered screenshot of the current canvas as a base64 PNG.

    In low-level mode, this includes the toolbar, selection handles,
    and cursor — exactly what a VLM agent would see.
    In high-level mode, this is just the canvas content.

    Returns a JSON object with a base64-encoded PNG in the "image" field.
    """
    env = _ensure_env()
    try:
        if env.action_mode == "low_level":
            img = env._render_composite()
        else:
            img = render_to_image(env.canvas)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        return json.dumps({
            "format": "png",
            "width": img.width,
            "height": img.height,
            "mode": env.action_mode,
            "image_base64": b64,
        })
    except RuntimeError as e:
        return json.dumps({"error": str(e)})


@mcp.tool()
def get_current_reward() -> str:
    """Compute and return the reward for the current canvas state.

    This does NOT end the episode — it's a preview of what the score
    would be if you submitted now. Use it to check your progress.
    """
    env = _ensure_env()
    try:
        from marketcanvas.reward import compute_reward
        breakdown = compute_reward(env.canvas, env._prompt)
        return json.dumps({
            "total": breakdown.total,
            "constraint_score": breakdown.constraint_score,
            "layout_score": breakdown.layout_score,
            "contrast_score": breakdown.contrast_score,
            "grid_score": breakdown.grid_score,
            "colorfulness_score": breakdown.colorfulness_score,
            "complexity_score": breakdown.complexity_score,
            "details": breakdown.details,
        }, indent=2)
    except RuntimeError as e:
        return json.dumps({"error": str(e)})


# ══════════════════════════════════════════════════════════════════════════════
#  HIGH-LEVEL SEMANTIC TOOLS
# ══════════════════════════════════════════════════════════════════════════════


@mcp.tool()
def add_text(
    content: str = "Hello",
    x: float = 200,
    y: float = 200,
    width: float = 400,
    height: float = 60,
    font_size: int = 24,
    text_color: str = "#000000",
    font_family: str = "sans",
    font_weight: str = "normal",
    text_align: str = "left",
) -> str:
    """Add a text element to the canvas.

    Parameters
    ----------
    content : str    — The text to display.
    x, y : float     — Top-left position on the 800×600 canvas.
    width, height : float — Bounding box (should fit the rendered text).
    font_size : int  — Size in points (24 = body, 36+ = headline).
    text_color : str — Hex color, e.g. "#FFFFFF".
    font_family : str — "sans", "serif", "mono", or "display".
    font_weight : str — "normal" or "bold".
    text_align : str — "left", "center", or "right".
    """
    env = _ensure_env()
    action = {
        "action": "add_element", "element_type": "text",
        "content": content, "x": x, "y": y,
        "width": width, "height": height,
        "font_size": font_size, "text_color": text_color,
        "font_family": font_family, "font_weight": font_weight,
        "text_align": text_align,
    }
    return _step_result(*env.step(action))


@mcp.tool()
def add_shape(
    x: float = 200,
    y: float = 200,
    width: float = 200,
    height: float = 60,
    color: str = "#4A90D9",
    shape_type: str = "rectangle",
    label: str = "",
    label_color: str = "#FFFFFF",
    border_radius: float = 0,
) -> str:
    """Add a shape (rectangle or button) to the canvas.

    Parameters
    ----------
    x, y : float     — Top-left position.
    width, height : float — Dimensions.
    color : str      — Fill color (hex).
    shape_type : str — "rectangle" or "button".
    label : str      — Optional text inside the shape.
    label_color : str — Color for the label text.
    border_radius : float — Rounded corners (0 = sharp).
    """
    env = _ensure_env()
    action = {
        "action": "add_element", "element_type": "shape",
        "x": x, "y": y, "width": width, "height": height,
        "color": color, "shape_type": shape_type,
        "label": label, "label_color": label_color,
        "border_radius": border_radius,
    }
    return _step_result(*env.step(action))


@mcp.tool()
def add_image(
    x: float = 200,
    y: float = 200,
    width: float = 200,
    height: float = 150,
    color: str = "#CCCCCC",
    border_radius: float = 0,
) -> str:
    """Add an image placeholder to the canvas.

    Images are represented as colored bounding boxes in this simulator.

    Parameters
    ----------
    x, y : float     — Top-left position.
    width, height : float — Dimensions.
    color : str      — Placeholder fill color.
    border_radius : float — Rounded corners.
    """
    env = _ensure_env()
    action = {
        "action": "add_element", "element_type": "image",
        "x": x, "y": y, "width": width, "height": height,
        "color": color, "border_radius": border_radius,
    }
    return _step_result(*env.step(action))


@mcp.tool()
def move_element(element_id: str, x: float, y: float) -> str:
    """Move an element to a new position.

    Parameters
    ----------
    element_id : str — ID of the element (from get_canvas_state).
    x, y : float    — New top-left position.
    """
    env = _ensure_env()
    return _step_result(*env.step({
        "action": "move_element", "element_id": element_id, "x": x, "y": y,
    }))


@mcp.tool()
def resize_element(element_id: str, width: float, height: float) -> str:
    """Resize an element.

    Parameters
    ----------
    element_id : str — ID of the element.
    width, height : float — New dimensions.
    """
    env = _ensure_env()
    return _step_result(*env.step({
        "action": "resize_element", "element_id": element_id,
        "width": width, "height": height,
    }))


@mcp.tool()
def change_color(
    element_id: str,
    color: str = "",
    text_color: str = "",
) -> str:
    """Change the color of an element.

    Parameters
    ----------
    element_id : str — ID of the element.
    color : str      — Fill/background color (hex). For shapes/images.
    text_color : str — Text foreground color (hex). For text elements.
    """
    env = _ensure_env()
    action: dict = {"action": "change_color", "element_id": element_id}
    if color:
        action["color"] = color
    if text_color:
        action["text_color"] = text_color
    return _step_result(*env.step(action))


@mcp.tool()
def change_text(
    element_id: str,
    content: str = "",
    font_size: int | None = None,
    font_family: str = "",
    font_weight: str = "",
    text_align: str = "",
) -> str:
    """Change the text content or typography of an element.

    Parameters
    ----------
    element_id : str — ID of the element.
    content : str    — New text content.
    font_size : int  — New font size.
    font_family : str — "sans", "serif", "mono", or "display".
    font_weight : str — "normal" or "bold".
    text_align : str — "left", "center", or "right".
    """
    env = _ensure_env()
    action: dict = {"action": "change_text", "element_id": element_id}
    if content:
        action["content"] = content
    if font_size is not None:
        action["font_size"] = font_size
    if font_family:
        action["font_family"] = font_family
    if font_weight:
        action["font_weight"] = font_weight
    if text_align:
        action["text_align"] = text_align
    return _step_result(*env.step(action))


@mcp.tool()
def remove_element(element_id: str) -> str:
    """Remove an element from the canvas.

    Parameters
    ----------
    element_id : str — ID of the element to remove.
    """
    env = _ensure_env()
    return _step_result(*env.step({
        "action": "remove_element", "element_id": element_id,
    }))


@mcp.tool()
def group_elements(element_ids: list[str], name: str = "") -> str:
    """Group multiple elements into a frame that can be moved together.

    Parameters
    ----------
    element_ids : list[str] — IDs of elements to group (minimum 2).
    name : str — Optional label for the group.
    """
    env = _ensure_env()
    return _step_result(*env.step({
        "action": "group_elements", "element_ids": element_ids, "name": name,
    }))


@mcp.tool()
def submit_design() -> str:
    """Submit the current design and end the episode.

    Returns the final reward score with a detailed breakdown across
    all six scoring dimensions.
    """
    env = _ensure_env()
    return _step_result(*env.step({"action": "submit"}))


# ══════════════════════════════════════════════════════════════════════════════
#  LOW-LEVEL COMPUTER-USE TOOLS
# ══════════════════════════════════════════════════════════════════════════════


@mcp.tool()
def mouse_move(x: int, y: int) -> str:
    """Move the mouse cursor to pixel position (x, y).

    In low-level mode, the canvas starts at y=48 (below the toolbar).
    The toolbar occupies y=0..47. The canvas area is (0, 48) to (800, 648).

    Parameters
    ----------
    x : int — Horizontal pixel position (0–799).
    y : int — Vertical pixel position (0 = top of toolbar, 48+ = canvas).
    """
    env = _ensure_env("low_level")
    return _step_result(*env.step({"action": "mouse_move", "x": x, "y": y}))


@mcp.tool()
def mouse_click() -> str:
    """Click at the current cursor position.

    What happens depends on what's under the cursor:
    - Toolbar button: activates that tool (Text, Shape, Image, Select)
    - Color swatch: sets the active color (applies to selected element)
    - Canvas with placement tool active: creates a new element
    - Canvas element with Select tool: selects the element
    - Submit button: ends the episode and returns the reward
    """
    env = _ensure_env("low_level")
    obs, reward, terminated, truncated, info = env.step({"action": "mouse_click"})
    result = {
        "action_result": info.get("action_result", ""),
        "semantic_action": info.get("semantic_action", ""),
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "step": obs["step"],
        "ui_state": obs.get("ui_state", {}),
    }
    if terminated or truncated:
        result["reward_breakdown"] = info.get("reward_breakdown")
    return json.dumps(result, indent=2)


@mcp.tool()
def mouse_drag(start_x: int, start_y: int, end_x: int, end_y: int) -> str:
    """Drag from (start_x, start_y) to (end_x, end_y).

    If the drag starts on an element, it moves that element by the
    drag delta. This maps to the semantic "move_element" action.

    Parameters
    ----------
    start_x, start_y : int — Starting pixel position.
    end_x, end_y : int     — Ending pixel position.
    """
    env = _ensure_env("low_level")
    obs, reward, terminated, truncated, info = env.step({
        "action": "mouse_drag",
        "start_x": start_x, "start_y": start_y,
        "end_x": end_x, "end_y": end_y,
    })
    result = {
        "action_result": info.get("action_result", ""),
        "semantic_action": info.get("semantic_action", ""),
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "step": obs["step"],
    }
    if terminated or truncated:
        result["reward_breakdown"] = info.get("reward_breakdown")
    return json.dumps(result, indent=2)


@mcp.tool()
def keyboard_type(text: str) -> str:
    """Type text into the currently selected element.

    An element must be selected first (click it with the Select tool).
    For text elements, this replaces the content.
    For shapes/buttons, this replaces the label.

    Parameters
    ----------
    text : str — The text to type.
    """
    env = _ensure_env("low_level")
    obs, reward, terminated, truncated, info = env.step({
        "action": "keyboard_type", "text": text,
    })
    result = {
        "action_result": info.get("action_result", ""),
        "semantic_action": info.get("semantic_action", ""),
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "step": obs["step"],
    }
    if terminated or truncated:
        result["reward_breakdown"] = info.get("reward_breakdown")
    return json.dumps(result, indent=2)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    mcp.run()
