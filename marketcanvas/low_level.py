"""Low-level (computer-use) action space for MarketCanvas-Env.

Maps pixel-level mouse/keyboard actions to semantic canvas operations
through a UI state machine.  This bridges the gap between the high-level
semantic action space (used for LLM tool-calling) and the raw
computer-use interface (mouse_move, click, drag, type) that a
vision-language model would need to learn for real software interaction.

Action types:
  mouse_move(x, y)                     — move cursor
  mouse_click()                        — click at current cursor position
  mouse_drag(start_x, start_y, end_x, end_y) — drag between two points
  keyboard_type(text)                  — type text into selected element
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .canvas import Canvas
from .constants import (
    DEFAULT_PLACED_HEIGHT,
    DEFAULT_PLACED_IMAGE_HEIGHT,
    DEFAULT_PLACED_WIDTH,
    TOOLBAR_HEIGHT,
)
from .ui import HitResult, UIState, hit_test


VALID_LOW_LEVEL_ACTIONS = {
    "mouse_move",
    "mouse_click",
    "mouse_drag",
    "keyboard_type",
}


@dataclass
class LowLevelResult:
    """Result of a low-level action."""

    success: bool
    message: str
    semantic_action: str = ""  # the high-level action this mapped to, if any
    element_id: str = ""


def dispatch_low_level(
    canvas: Canvas,
    ui_state: UIState,
    action: dict[str, Any],
) -> LowLevelResult:
    """Execute a low-level action, updating both canvas and UI state.

    Parameters
    ----------
    canvas : Canvas
        Mutable canvas.
    ui_state : UIState
        Mutable UI state (cursor pos, active tool, selection).
    action : dict
        Must contain "action" key with one of VALID_LOW_LEVEL_ACTIONS.
    """
    action_type = action.get("action")
    if action_type not in VALID_LOW_LEVEL_ACTIONS:
        return LowLevelResult(
            success=False,
            message=f"Unknown low-level action '{action_type}'. "
                    f"Valid: {sorted(VALID_LOW_LEVEL_ACTIONS)}",
        )

    handler = _LL_HANDLERS[action_type]
    return handler(canvas, ui_state, action)


# ── Handlers ──────────────────────────────────────────────────────────────────


def _handle_mouse_move(
    canvas: Canvas, ui: UIState, action: dict,
) -> LowLevelResult:
    x = int(action.get("x", 0))
    y = int(action.get("y", 0))
    ui.cursor_x = max(0, x)
    ui.cursor_y = max(0, y)
    return LowLevelResult(success=True, message=f"Cursor moved to ({x}, {y})")


def _handle_mouse_click(
    canvas: Canvas, ui: UIState, action: dict,
) -> LowLevelResult:
    hit = hit_test(ui.cursor_x, ui.cursor_y, canvas)

    # ── Toolbar button clicks ────────────────────────────────────────────
    if hit.target == "toolbar_button" and hit.button is not None:
        btn = hit.button

        if btn.name == "submit":
            return LowLevelResult(
                success=True,
                message="Submit clicked",
                semantic_action="submit",
            )

        # Tool selection
        ui.active_tool = btn.name
        ui.selected_element_id = ""
        return LowLevelResult(
            success=True,
            message=f"Tool changed to '{btn.name}'",
        )

    # ── Color swatch clicks ──────────────────────────────────────────────
    if hit.target == "swatch" and hit.swatch is not None:
        ui.active_color = hit.swatch.color
        # If an element is selected, apply the colour immediately
        if ui.selected_element_id:
            elem = canvas.get_element(ui.selected_element_id)
            if elem is not None:
                if hasattr(elem, "text_color"):
                    canvas.update_element(ui.selected_element_id,
                                          text_color=hit.swatch.color)
                else:
                    canvas.update_element(ui.selected_element_id,
                                          color=hit.swatch.color)
                return LowLevelResult(
                    success=True,
                    message=f"Applied color {hit.swatch.color} to '{ui.selected_element_id}'",
                    semantic_action="change_color",
                    element_id=ui.selected_element_id,
                )
        return LowLevelResult(
            success=True,
            message=f"Active color set to {hit.swatch.color}",
        )

    # ── Canvas clicks ────────────────────────────────────────────────────
    if not ui.cursor_on_canvas():
        return LowLevelResult(success=True, message="Clicked on toolbar (no action)")

    cx, cy = ui.canvas_coords()

    # Placement tools: click on canvas creates an element
    if ui.active_tool in ("text", "shape", "image"):
        return _place_element(canvas, ui, cx, cy)

    # Select tool: click on element selects it, click on empty deselects
    if ui.active_tool == "select":
        if hit.target == "element":
            ui.selected_element_id = hit.element_id
            return LowLevelResult(
                success=True,
                message=f"Selected element '{hit.element_id}'",
                element_id=hit.element_id,
            )
        else:
            ui.selected_element_id = ""
            return LowLevelResult(success=True, message="Selection cleared")

    return LowLevelResult(success=True, message="Click (no effect)")


def _handle_mouse_drag(
    canvas: Canvas, ui: UIState, action: dict,
) -> LowLevelResult:
    sx = int(action.get("start_x", ui.cursor_x))
    sy = int(action.get("start_y", ui.cursor_y))
    ex = int(action.get("end_x", 0))
    ey = int(action.get("end_y", 0))

    # Update cursor to end position
    ui.cursor_x = ex
    ui.cursor_y = ey

    # Only meaningful on the canvas
    if sy < TOOLBAR_HEIGHT and ey < TOOLBAR_HEIGHT:
        return LowLevelResult(success=True, message="Drag on toolbar (no effect)")

    # Convert to canvas coords
    scx, scy = sx, sy - TOOLBAR_HEIGHT
    ecx, ecy = ex, ey - TOOLBAR_HEIGHT

    # Find what we started dragging from
    start_hit = hit_test(sx, sy, canvas)
    if start_hit.target == "element":
        eid = start_hit.element_id
        elem = canvas.get_element(eid)
        if elem is None:
            return LowLevelResult(success=False, message="Drag source element not found")

        dx = ecx - scx
        dy = ecy - scy
        canvas.update_element(eid, x=elem.x + dx, y=elem.y + dy)
        ui.selected_element_id = eid

        return LowLevelResult(
            success=True,
            message=f"Dragged '{eid}' by ({dx}, {dy})",
            semantic_action="move_element",
            element_id=eid,
        )

    return LowLevelResult(success=True, message="Drag on empty canvas (no effect)")


def _handle_keyboard_type(
    canvas: Canvas, ui: UIState, action: dict,
) -> LowLevelResult:
    text = action.get("text", "")
    if not text:
        return LowLevelResult(success=False, message="keyboard_type requires 'text'")

    if not ui.selected_element_id:
        return LowLevelResult(
            success=False,
            message="No element selected — keyboard input ignored",
        )

    elem = canvas.get_element(ui.selected_element_id)
    if elem is None:
        return LowLevelResult(success=False, message="Selected element not found")

    if hasattr(elem, "content"):
        canvas.update_element(ui.selected_element_id, content=text)
        return LowLevelResult(
            success=True,
            message=f"Typed '{text}' into '{ui.selected_element_id}'",
            semantic_action="change_text",
            element_id=ui.selected_element_id,
        )
    elif hasattr(elem, "label"):
        canvas.update_element(ui.selected_element_id, label=text)
        return LowLevelResult(
            success=True,
            message=f"Typed '{text}' into label of '{ui.selected_element_id}'",
            semantic_action="change_text",
            element_id=ui.selected_element_id,
        )

    return LowLevelResult(
        success=False,
        message=f"Element '{ui.selected_element_id}' is not text-editable",
    )


# ── Placement helper ──────────────────────────────────────────────────────────


def _place_element(
    canvas: Canvas, ui: UIState, cx: int, cy: int,
) -> LowLevelResult:
    """Place a new element at canvas coords (cx, cy) based on active tool."""
    tool = ui.active_tool
    # Center the element on the click point
    w = DEFAULT_PLACED_WIDTH
    h = DEFAULT_PLACED_IMAGE_HEIGHT if tool == "image" else DEFAULT_PLACED_HEIGHT
    x = cx - w / 2
    y = cy - h / 2

    if tool == "text":
        elem = canvas.add_element(
            "text", content="New Text", font_size=24,
            text_color=ui.active_color,
            x=x, y=y, width=w, height=h,
        )
    elif tool == "shape":
        elem = canvas.add_element(
            "shape", shape_type="button",
            color=ui.active_color,
            x=x, y=y, width=w, height=h,
        )
    elif tool == "image":
        elem = canvas.add_element(
            "image", color=ui.active_color,
            x=x, y=y, width=w, height=h,
        )
    else:
        return LowLevelResult(success=False, message=f"Unknown tool '{tool}'")

    ui.selected_element_id = elem.id
    # Switch back to select tool after placement
    ui.active_tool = "select"

    return LowLevelResult(
        success=True,
        message=f"Placed {tool} '{elem.id}' at ({cx}, {cy})",
        semantic_action="add_element",
        element_id=elem.id,
    )


_LL_HANDLERS = {
    "mouse_move": _handle_mouse_move,
    "mouse_click": _handle_mouse_click,
    "mouse_drag": _handle_mouse_drag,
    "keyboard_type": _handle_keyboard_type,
}
