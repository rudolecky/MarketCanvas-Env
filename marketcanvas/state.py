"""Observation builders: semantic (JSON) and visual (pixel array) state."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .canvas import Canvas

from .elements import GroupElement


def get_semantic_state(canvas: Canvas) -> dict:
    """Build the semantic observation: a structured dict of the canvas.

    This is the primary observation an LLM agent receives. It includes
    every element's properties plus pairwise spatial relationships
    (overlap detection) and group hierarchy.
    """
    elements = canvas.elements  # already z-sorted
    element_dicts = []

    for elem in elements:
        d = elem.to_dict()
        # Add derived spatial info
        cx, cy = elem.center()
        d["center_x"] = round(cx, 1)
        d["center_y"] = round(cy, 1)
        d["in_bounds"] = (
            elem.x >= 0
            and elem.y >= 0
            and elem.x + elem.width <= canvas.width
            and elem.y + elem.height <= canvas.height
        )
        element_dicts.append(d)

    # Pairwise overlap list (only report pairs that actually overlap)
    # Exclude group elements from overlap checks — they are virtual containers.
    non_groups = [e for e in elements if not isinstance(e, GroupElement)]
    overlaps = []
    for i, a in enumerate(non_groups):
        for b in non_groups[i + 1 :]:
            if a.overlaps(b):
                overlaps.append({"a": a.id, "b": b.id})

    # Group hierarchy
    groups = []
    for g in canvas.groups:
        groups.append({
            "group_id": g.id,
            "name": g.name,
            "children": list(g.children),
        })

    return {
        "canvas": {
            "width": canvas.width,
            "height": canvas.height,
            "background_color": canvas.background_color,
        },
        "elements": element_dicts,
        "spatial": {
            "total_elements": len(elements),
            "overlapping_pairs": overlaps,
        },
        "groups": groups,
    }


def get_visual_state(canvas: Canvas) -> np.ndarray:
    """Render the canvas to an RGB numpy array (H, W, 3) uint8.

    This is the optional visual observation for VLM-based training.
    Delegates to render.py for the actual drawing.
    """
    from .render import render_to_image

    img = render_to_image(canvas)
    return np.array(img)
