"""Gymnasium-compatible RL environment for MarketCanvas.

Supports two action modes:
  - "high_level": Semantic actions (add_element, move_element, etc.)
  - "low_level":  Computer-use actions (mouse_move, click, drag, type)

The low-level mode wraps the same canvas engine with a visual UI chrome
(toolbar, color palette, selection handles) and maps pixel-level
interactions to semantic operations through a state machine.
"""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
import numpy as np
from PIL import Image

from .canvas import Canvas
from .constants import CANVAS_WIDTH, CANVAS_HEIGHT, DEFAULT_MAX_STEPS, TOOLBAR_HEIGHT, STEP_PENALTY
from .state import get_semantic_state, get_visual_state
from .actions import dispatch, VALID_ACTIONS, ActionResult
from .low_level import dispatch_low_level, LowLevelResult, VALID_LOW_LEVEL_ACTIONS
from .reward import compute_reward, RewardBreakdown
from .render import render_to_image
from .templates import create_canvas_from_template
from .ui import UIState, render_toolbar, render_selection_overlay, render_cursor


class MarketCanvasEnv(gym.Env):
    """A minimalist 2D design canvas RL environment.

    Parameters
    ----------
    action_mode : "high_level" | "low_level"
        "high_level" — semantic dict actions (add_element, move, etc.).
        "low_level"  — computer-use actions (mouse_move, click, drag, type)
                       with a rendered toolbar UI.

    Reward shaping: the reward function outputs a continuous quality
    score (potential).  At each step, the agent receives the delta
    improvement (Φ(s') - Φ(s)) minus a small step penalty.  This is
    potential-based reward shaping (Ng et al., 1999) — it preserves
    the optimal policy while providing dense learning signal.

    The episode ends when the agent issues a "submit" action (high-level)
    or clicks the Submit button (low-level), or the step limit is reached.
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        width: int = CANVAS_WIDTH,
        height: int = CANVAS_HEIGHT,
        max_steps: int = DEFAULT_MAX_STEPS,
        render_mode: str | None = None,
        action_mode: Literal["high_level", "low_level"] = "high_level",
    ):
        super().__init__()
        self.canvas_width = width
        self.canvas_height = height
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.action_mode = action_mode

        self.action_space = gym.spaces.Dict({})  # placeholder
        self.observation_space = gym.spaces.Dict({})  # placeholder

        self._canvas: Canvas | None = None
        self._prompt: str = ""
        self._step: int = 0
        self._done: bool = False
        self._last_reward: RewardBreakdown | None = None
        self._ui_state: UIState = UIState()
        self._prev_potential: float = 0.0  # for delta reward shaping

    # ── Gym interface ─────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict, dict]:
        """Reset the environment for a new episode.

        Options
        -------
        prompt : str
            The target design brief.
        template : str
            A named pre-populated template (e.g. "sale_banner").
        """
        super().reset(seed=seed)
        opts = options or {}
        self._prompt = opts.get("prompt", "Create a marketing banner.")

        template_name = opts.get("template")
        if template_name:
            self._canvas = create_canvas_from_template(template_name)
        else:
            self._canvas = Canvas(
                width=self.canvas_width, height=self.canvas_height,
            )

        self._step = 0
        self._done = False
        self._last_reward = None
        self._ui_state = UIState()
        # Compute initial potential for delta reward shaping
        self._prev_potential = compute_reward(self._canvas, self._prompt).total
        return self._obs(), {}

    def step(self, action: dict[str, Any]) -> tuple[dict, float, bool, bool, dict]:
        """Execute one action.

        Returns (obs, reward, terminated, truncated, info).
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset().")

        self._step += 1

        if self.action_mode == "low_level":
            return self._step_low_level(action)
        else:
            return self._step_high_level(action)

    def render(self):
        if self._canvas is None:
            return None
        if self.render_mode == "rgb_array":
            if self.action_mode == "low_level":
                return np.array(self._render_composite())
            return get_visual_state(self._canvas)
        elif self.render_mode == "human":
            if self.action_mode == "low_level":
                self._render_composite().show()
            else:
                render_to_image(self._canvas).show()
            return None
        return None

    # ── High-level step ───────────────────────────────────────────────────

    def _step_high_level(self, action: dict) -> tuple[dict, float, bool, bool, dict]:
        result: ActionResult = dispatch(self._canvas, action)
        terminated = action.get("action") == "submit"
        truncated = self._step >= self.max_steps and not terminated
        self._done = terminated or truncated

        info: dict[str, Any] = {"action_result": result.message}
        reward = self._compute_shaped_reward(info)

        return self._obs(), reward, terminated, truncated, info

    # ── Low-level step ────────────────────────────────────────────────────

    def _step_low_level(self, action: dict) -> tuple[dict, float, bool, bool, dict]:
        result: LowLevelResult = dispatch_low_level(
            self._canvas, self._ui_state, action,
        )

        terminated = result.semantic_action == "submit"
        truncated = self._step >= self.max_steps and not terminated
        self._done = terminated or truncated

        info: dict[str, Any] = {
            "action_result": result.message,
            "semantic_action": result.semantic_action,
        }
        reward = self._compute_shaped_reward(info)

        return self._obs(), reward, terminated, truncated, info

    # ── Shared helpers ────────────────────────────────────────────────────

    def _compute_shaped_reward(self, info: dict) -> float:
        """Compute delta reward: Φ(s') - Φ(s) - step_penalty.

        Potential-based reward shaping (Ng et al., 1999).  The reward
        function is computed after every action, and the agent receives
        the improvement delta minus a small step cost.  This provides
        dense learning signal while preserving the optimal policy.

        At terminal steps, the full reward breakdown is included in info.
        """
        breakdown = compute_reward(self._canvas, self._prompt)
        current_potential = breakdown.total
        delta = current_potential - self._prev_potential
        reward = delta - STEP_PENALTY
        self._prev_potential = current_potential
        self._last_reward = breakdown

        info["potential"] = round(current_potential, 4)
        info["delta"] = round(delta, 4)

        if self._done:
            info["reward_breakdown"] = {
                "constraint": breakdown.constraint_score,
                "layout": breakdown.layout_score,
                "contrast": breakdown.contrast_score,
                "grid": breakdown.grid_score,
                "colorfulness": breakdown.colorfulness_score,
                "complexity": breakdown.complexity_score,
                "details": breakdown.details,
            }

        return reward

    def _obs(self) -> dict:
        obs = {
            "semantic": get_semantic_state(self._canvas),
            "prompt": self._prompt,
            "step": self._step,
            "max_steps": self.max_steps,
        }
        if self.action_mode == "low_level":
            obs["ui_state"] = self._ui_state.to_dict()
        return obs

    def _render_composite(self) -> Image.Image:
        """Render toolbar + canvas + selection overlay + cursor."""
        toolbar = render_toolbar(self._ui_state)
        canvas_img = render_to_image(self._canvas)

        # Selection overlay
        sel_overlay = render_selection_overlay(self._canvas, self._ui_state)
        if sel_overlay is not None:
            canvas_img = canvas_img.convert("RGBA")
            canvas_img = Image.alpha_composite(canvas_img, sel_overlay)
            canvas_img = canvas_img.convert("RGB")

        # Composite: toolbar on top, canvas below
        total_h = TOOLBAR_HEIGHT + self._canvas.height
        composite = Image.new("RGB", (self._canvas.width, total_h))
        composite.paste(toolbar.convert("RGB"), (0, 0))
        composite.paste(canvas_img, (0, TOOLBAR_HEIGHT))

        # Cursor
        render_cursor(composite, self._ui_state)

        return composite

    @property
    def canvas(self) -> Canvas:
        if self._canvas is None:
            raise RuntimeError("Environment not initialised. Call reset().")
        return self._canvas

    @property
    def ui_state(self) -> UIState:
        return self._ui_state

    @property
    def last_reward(self) -> RewardBreakdown | None:
        return self._last_reward
