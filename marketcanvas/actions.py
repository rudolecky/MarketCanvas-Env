"""High-level semantic action space for the MarketCanvas environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .canvas import Canvas
from .constants import VALID_FONT_FAMILIES, VALID_FONT_WEIGHTS, VALID_TEXT_ALIGNS


# ── Action definitions ────────────────────────────────────────────────────────

VALID_ACTIONS = {
    # Core CRUD
    "add_element",
    "remove_element",
    "move_element",
    "resize_element",
    "change_color",
    "change_text",
    # Visual styling
    "set_opacity",
    "set_rotation",
    "set_border",
    "set_border_radius",
    "set_shadow",
    # Grouping
    "group_elements",
    "ungroup",
    "move_group",
    # Episode control
    "submit",
}


@dataclass
class ActionResult:
    """Returned by dispatch() to report what happened."""

    success: bool
    message: str
    element_id: str | None = None


# ── Dispatch ──────────────────────────────────────────────────────────────────


def dispatch(canvas: Canvas, action: dict[str, Any]) -> ActionResult:
    """Validate and execute a single action on the canvas."""
    action_type = action.get("action")
    if action_type not in VALID_ACTIONS:
        return ActionResult(
            success=False,
            message=f"Unknown action '{action_type}'. Valid: {sorted(VALID_ACTIONS)}",
        )
    try:
        handler = _HANDLERS[action_type]
        return handler(canvas, action)
    except Exception as exc:
        return ActionResult(success=False, message=f"Action failed: {exc}")


# ── Core handlers ─────────────────────────────────────────────────────────────


def _handle_add(canvas: Canvas, action: dict) -> ActionResult:
    elem_type = action.get("element_type", "shape")
    params = {k: v for k, v in action.items() if k not in ("action", "element_type")}
    elem = canvas.add_element(elem_type, **params)
    return ActionResult(
        success=True,
        message=f"Added {elem_type} '{elem.id}'",
        element_id=elem.id,
    )


def _handle_remove(canvas: Canvas, action: dict) -> ActionResult:
    eid = action.get("element_id", "")
    if canvas.remove_element(eid):
        return ActionResult(success=True, message=f"Removed '{eid}'", element_id=eid)
    return ActionResult(success=False, message=f"Element '{eid}' not found")


def _handle_move(canvas: Canvas, action: dict) -> ActionResult:
    eid = action.get("element_id", "")
    updates = {}
    if "x" in action:
        updates["x"] = float(action["x"])
    if "y" in action:
        updates["y"] = float(action["y"])
    if not updates:
        return ActionResult(success=False, message="move_element requires x and/or y")
    elem = canvas.update_element(eid, **updates)
    if elem is None:
        return ActionResult(success=False, message=f"Element '{eid}' not found")
    return ActionResult(
        success=True, message=f"Moved '{eid}' to ({elem.x}, {elem.y})", element_id=eid
    )


def _handle_resize(canvas: Canvas, action: dict) -> ActionResult:
    eid = action.get("element_id", "")
    updates = {}
    if "width" in action:
        updates["width"] = float(action["width"])
    if "height" in action:
        updates["height"] = float(action["height"])
    if not updates:
        return ActionResult(
            success=False, message="resize_element requires width and/or height"
        )
    elem = canvas.update_element(eid, **updates)
    if elem is None:
        return ActionResult(success=False, message=f"Element '{eid}' not found")
    return ActionResult(
        success=True,
        message=f"Resized '{eid}' to ({elem.width}x{elem.height})",
        element_id=eid,
    )


def _handle_change_color(canvas: Canvas, action: dict) -> ActionResult:
    eid = action.get("element_id", "")
    updates = {}
    if "color" in action:
        updates["color"] = action["color"]
    if "text_color" in action:
        updates["text_color"] = action["text_color"]
    if "label_color" in action:
        updates["label_color"] = action["label_color"]
    if not updates:
        return ActionResult(
            success=False, message="change_color requires color and/or text_color"
        )
    elem = canvas.update_element(eid, **updates)
    if elem is None:
        return ActionResult(success=False, message=f"Element '{eid}' not found")
    return ActionResult(
        success=True, message=f"Changed colors on '{eid}'", element_id=eid
    )


def _handle_change_text(canvas: Canvas, action: dict) -> ActionResult:
    eid = action.get("element_id", "")
    updates = {}
    if "content" in action:
        updates["content"] = action["content"]
    if "label" in action:
        updates["label"] = action["label"]
    if "font_size" in action:
        updates["font_size"] = int(action["font_size"])
    if "font_family" in action:
        ff = action["font_family"]
        if ff not in VALID_FONT_FAMILIES:
            return ActionResult(
                success=False,
                message=f"Invalid font_family '{ff}'. Valid: {VALID_FONT_FAMILIES}",
            )
        updates["font_family"] = ff
    if "font_weight" in action:
        fw = action["font_weight"]
        if fw not in VALID_FONT_WEIGHTS:
            return ActionResult(
                success=False,
                message=f"Invalid font_weight '{fw}'. Valid: {VALID_FONT_WEIGHTS}",
            )
        updates["font_weight"] = fw
    if "text_align" in action:
        ta = action["text_align"]
        if ta not in VALID_TEXT_ALIGNS:
            return ActionResult(
                success=False,
                message=f"Invalid text_align '{ta}'. Valid: {VALID_TEXT_ALIGNS}",
            )
        updates["text_align"] = ta
    if not updates:
        return ActionResult(
            success=False,
            message="change_text requires content, label, font_size, "
            "font_family, font_weight, or text_align",
        )
    elem = canvas.update_element(eid, **updates)
    if elem is None:
        return ActionResult(success=False, message=f"Element '{eid}' not found")
    return ActionResult(
        success=True, message=f"Updated text on '{eid}'", element_id=eid
    )


# ── Visual styling handlers ──────────────────────────────────────────────────


def _handle_set_opacity(canvas: Canvas, action: dict) -> ActionResult:
    eid = action.get("element_id", "")
    val = action.get("opacity")
    if val is None:
        return ActionResult(success=False, message="set_opacity requires opacity (0.0–1.0)")
    val = max(0.0, min(1.0, float(val)))
    elem = canvas.update_element(eid, opacity=val)
    if elem is None:
        return ActionResult(success=False, message=f"Element '{eid}' not found")
    return ActionResult(success=True, message=f"Set opacity on '{eid}' to {val}", element_id=eid)


def _handle_set_rotation(canvas: Canvas, action: dict) -> ActionResult:
    eid = action.get("element_id", "")
    val = action.get("rotation")
    if val is None:
        return ActionResult(success=False, message="set_rotation requires rotation (degrees)")
    val = float(val) % 360.0
    elem = canvas.update_element(eid, rotation=val)
    if elem is None:
        return ActionResult(success=False, message=f"Element '{eid}' not found")
    return ActionResult(
        success=True, message=f"Set rotation on '{eid}' to {val}°", element_id=eid
    )


def _handle_set_border(canvas: Canvas, action: dict) -> ActionResult:
    eid = action.get("element_id", "")
    updates = {}
    if "border_color" in action:
        updates["border_color"] = action["border_color"]
    if "border_width" in action:
        updates["border_width"] = max(0.0, float(action["border_width"]))
    if not updates:
        return ActionResult(
            success=False, message="set_border requires border_color and/or border_width"
        )
    elem = canvas.update_element(eid, **updates)
    if elem is None:
        return ActionResult(success=False, message=f"Element '{eid}' not found")
    return ActionResult(success=True, message=f"Set border on '{eid}'", element_id=eid)


def _handle_set_border_radius(canvas: Canvas, action: dict) -> ActionResult:
    eid = action.get("element_id", "")
    val = action.get("border_radius")
    if val is None:
        return ActionResult(success=False, message="set_border_radius requires border_radius")
    val = max(0.0, float(val))
    elem = canvas.update_element(eid, border_radius=val)
    if elem is None:
        return ActionResult(success=False, message=f"Element '{eid}' not found")
    return ActionResult(
        success=True, message=f"Set border_radius on '{eid}' to {val}", element_id=eid
    )


def _handle_set_shadow(canvas: Canvas, action: dict) -> ActionResult:
    eid = action.get("element_id", "")
    updates = {}
    if "shadow_color" in action:
        updates["shadow_color"] = action["shadow_color"]
    if "shadow_offset_x" in action:
        updates["shadow_offset_x"] = float(action["shadow_offset_x"])
    if "shadow_offset_y" in action:
        updates["shadow_offset_y"] = float(action["shadow_offset_y"])
    if "shadow_blur" in action:
        updates["shadow_blur"] = max(0.0, float(action["shadow_blur"]))
    if not updates:
        return ActionResult(
            success=False,
            message="set_shadow requires shadow_color and optionally "
            "shadow_offset_x, shadow_offset_y, shadow_blur",
        )
    elem = canvas.update_element(eid, **updates)
    if elem is None:
        return ActionResult(success=False, message=f"Element '{eid}' not found")
    return ActionResult(success=True, message=f"Set shadow on '{eid}'", element_id=eid)


# ── Group handlers ────────────────────────────────────────────────────────────


def _handle_group_elements(canvas: Canvas, action: dict) -> ActionResult:
    element_ids = action.get("element_ids", [])
    name = action.get("name", "")
    if not element_ids or len(element_ids) < 2:
        return ActionResult(
            success=False, message="group_elements requires at least 2 element_ids"
        )
    group = canvas.group_elements(element_ids, name=name)
    if group is None:
        return ActionResult(success=False, message="One or more element IDs not found")
    return ActionResult(
        success=True,
        message=f"Created group '{group.id}' with {len(element_ids)} children",
        element_id=group.id,
    )


def _handle_ungroup(canvas: Canvas, action: dict) -> ActionResult:
    gid = action.get("element_id", "")
    if canvas.ungroup(gid):
        return ActionResult(success=True, message=f"Ungrouped '{gid}'", element_id=gid)
    return ActionResult(success=False, message=f"Group '{gid}' not found")


def _handle_move_group(canvas: Canvas, action: dict) -> ActionResult:
    gid = action.get("element_id", "")
    x = action.get("x")
    y = action.get("y")
    if x is None or y is None:
        return ActionResult(success=False, message="move_group requires x and y")
    group = canvas.move_group(gid, float(x), float(y))
    if group is None:
        return ActionResult(success=False, message=f"Group '{gid}' not found")
    return ActionResult(
        success=True,
        message=f"Moved group '{gid}' to ({group.x}, {group.y})",
        element_id=gid,
    )


# ── Episode control ───────────────────────────────────────────────────────────


def _handle_submit(canvas: Canvas, action: dict) -> ActionResult:
    return ActionResult(success=True, message="Episode submitted")


_HANDLERS = {
    "add_element": _handle_add,
    "remove_element": _handle_remove,
    "move_element": _handle_move,
    "resize_element": _handle_resize,
    "change_color": _handle_change_color,
    "change_text": _handle_change_text,
    "set_opacity": _handle_set_opacity,
    "set_rotation": _handle_set_rotation,
    "set_border": _handle_set_border,
    "set_border_radius": _handle_set_border_radius,
    "set_shadow": _handle_set_shadow,
    "group_elements": _handle_group_elements,
    "ungroup": _handle_ungroup,
    "move_group": _handle_move_group,
    "submit": _handle_submit,
}
