"""Tests for the low-level (computer-use) action space."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from marketcanvas import MarketCanvasEnv
from marketcanvas.constants import TOOLBAR_HEIGHT


TB = TOOLBAR_HEIGHT


class TestLowLevelBasics:
    def test_low_level_reset(self):
        env = MarketCanvasEnv(action_mode="low_level")
        obs, _ = env.reset(options={"prompt": "Test"})
        assert "ui_state" in obs
        assert obs["ui_state"]["active_tool"] == "select"

    def test_mouse_move(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        obs, *_ = env.step({"action": "mouse_move", "x": 100, "y": 200})
        assert obs["ui_state"]["cursor_x"] == 100
        assert obs["ui_state"]["cursor_y"] == 200

    def test_render_composite_shape(self):
        env = MarketCanvasEnv(action_mode="low_level", render_mode="rgb_array")
        env.reset()
        arr = env.render()
        assert arr is not None
        assert arr.shape == (600 + TB, 800, 3)


class TestLowLevelToolSelection:
    def test_click_text_tool(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        env.step({"action": "mouse_move", "x": 135, "y": 24})
        obs, *_ = env.step({"action": "mouse_click"})
        assert obs["ui_state"]["active_tool"] == "text"

    def test_click_shape_tool(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        env.step({"action": "mouse_move", "x": 221, "y": 24})
        obs, *_ = env.step({"action": "mouse_click"})
        assert obs["ui_state"]["active_tool"] == "shape"

    def test_click_image_tool(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        env.step({"action": "mouse_move", "x": 307, "y": 24})
        obs, *_ = env.step({"action": "mouse_click"})
        assert obs["ui_state"]["active_tool"] == "image"


class TestLowLevelPlacement:
    def test_place_text(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        # Select text tool
        env.step({"action": "mouse_move", "x": 135, "y": 24})
        env.step({"action": "mouse_click"})
        # Click on canvas to place
        env.step({"action": "mouse_move", "x": 400, "y": TB + 300})
        obs, _, _, _, info = env.step({"action": "mouse_click"})
        assert "add_element" in info.get("semantic_action", "")
        assert len(obs["semantic"]["elements"]) == 1
        assert obs["semantic"]["elements"][0]["element_type"] == "text"

    def test_place_shape(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        env.step({"action": "mouse_move", "x": 221, "y": 24})
        env.step({"action": "mouse_click"})
        env.step({"action": "mouse_move", "x": 400, "y": TB + 300})
        obs, _, _, _, info = env.step({"action": "mouse_click"})
        assert len(obs["semantic"]["elements"]) == 1
        assert obs["semantic"]["elements"][0]["element_type"] == "shape"

    def test_tool_resets_to_select_after_placement(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        env.step({"action": "mouse_move", "x": 135, "y": 24})
        env.step({"action": "mouse_click"})  # text tool
        env.step({"action": "mouse_move", "x": 400, "y": TB + 300})
        obs, *_ = env.step({"action": "mouse_click"})  # place
        assert obs["ui_state"]["active_tool"] == "select"


class TestLowLevelEditing:
    def test_keyboard_type(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        # Place text
        env.step({"action": "mouse_move", "x": 135, "y": 24})
        env.step({"action": "mouse_click"})
        env.step({"action": "mouse_move", "x": 400, "y": TB + 300})
        env.step({"action": "mouse_click"})
        # Type
        obs, _, _, _, info = env.step({"action": "keyboard_type", "text": "HELLO"})
        eid = obs["ui_state"]["selected_element_id"]
        elem = next(e for e in obs["semantic"]["elements"] if e["id"] == eid)
        assert elem["content"] == "HELLO"

    def test_keyboard_type_no_selection(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        _, _, _, _, info = env.step({"action": "keyboard_type", "text": "X"})
        assert "No element selected" in info["action_result"]

    def test_drag_moves_element(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        # Place a shape
        env.step({"action": "mouse_move", "x": 221, "y": 24})
        env.step({"action": "mouse_click"})
        env.step({"action": "mouse_move", "x": 400, "y": TB + 300})
        env.step({"action": "mouse_click"})
        # Get initial position
        elem_before = env.canvas.elements[0]
        old_x, old_y = elem_before.x, elem_before.y
        # Drag it 50px right, 30px down
        obs, _, _, _, info = env.step({
            "action": "mouse_drag",
            "start_x": 400, "start_y": TB + 300,
            "end_x": 450, "end_y": TB + 330,
        })
        assert "move_element" in info.get("semantic_action", "")
        elem_after = env.canvas.elements[0]
        assert elem_after.x == old_x + 50
        assert elem_after.y == old_y + 30

    def test_color_swatch_applies_to_selected(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        # Place a shape (auto-selected)
        env.step({"action": "mouse_move", "x": 221, "y": 24})
        env.step({"action": "mouse_click"})
        env.step({"action": "mouse_move", "x": 400, "y": TB + 300})
        env.step({"action": "mouse_click"})
        # Click red swatch (3rd swatch)
        from marketcanvas.ui import TOOLBAR_SWATCHES
        red_sw = next(s for s in TOOLBAR_SWATCHES if s.color == "#FF0000")
        env.step({"action": "mouse_move", "x": red_sw.x + 5, "y": red_sw.y + 5})
        obs, _, _, _, info = env.step({"action": "mouse_click"})
        assert "change_color" in info.get("semantic_action", "")


class TestLowLevelSubmit:
    def test_submit_button_terminates(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset()
        # Click Submit button
        env.step({"action": "mouse_move", "x": 754, "y": 24})
        obs, reward, term, trunc, info = env.step({"action": "mouse_click"})
        assert term is True
        assert "reward_breakdown" in info

    def test_submit_produces_reward(self):
        env = MarketCanvasEnv(action_mode="low_level")
        env.reset(options={"prompt": "Create a banner with a headline"})
        # Place a headline
        env.step({"action": "mouse_move", "x": 135, "y": 24})
        env.step({"action": "mouse_click"})
        env.step({"action": "mouse_move", "x": 400, "y": TB + 200})
        env.step({"action": "mouse_click"})
        env.step({"action": "keyboard_type", "text": "MY HEADLINE"})
        # Submit
        env.step({"action": "mouse_move", "x": 754, "y": 24})
        _, reward, term, _, info = env.step({"action": "mouse_click"})
        assert term is True
        assert info["reward_breakdown"]["constraint"] > 0
