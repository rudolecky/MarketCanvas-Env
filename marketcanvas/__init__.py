"""MarketCanvas-Env: A minimalist 2D design canvas RL environment."""

from .constants import *  # noqa: F401,F403 — all constants are public config
from .elements import (
    CanvasElement,
    TextElement,
    ShapeElement,
    ImageElement,
    GroupElement,
    create_element,
)
from .canvas import Canvas
from .env import MarketCanvasEnv
from .actions import dispatch, VALID_ACTIONS
from .reward import compute_reward, RewardBreakdown
from .state import get_semantic_state, get_visual_state
from .render import render_to_image, save_png, measure_text, sample_rendered_color
from .templates import create_canvas_from_template, list_templates
from .ui import UIState
from .low_level import dispatch_low_level, VALID_LOW_LEVEL_ACTIONS

__all__ = [
    "Canvas",
    "CanvasElement",
    "TextElement",
    "ShapeElement",
    "ImageElement",
    "GroupElement",
    "create_element",
    "MarketCanvasEnv",
    "dispatch",
    "VALID_ACTIONS",
    "compute_reward",
    "RewardBreakdown",
    "get_semantic_state",
    "get_visual_state",
    "render_to_image",
    "save_png",
    "create_canvas_from_template",
    "list_templates",
]
