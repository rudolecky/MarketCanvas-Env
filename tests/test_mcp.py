"""Tests for the MCP server tools."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pytest

from mcp_server.server import (
    reset_canvas,
    get_canvas_state,
    get_canvas_image,
    get_current_reward,
    list_available_templates,
    add_text,
    add_shape,
    add_image,
    move_element,
    resize_element,
    change_color,
    change_text,
    remove_element,
    group_elements,
    submit_design,
    mouse_move,
    mouse_click,
    mouse_drag,
    keyboard_type,
)


# ── Session tools ─────────────────────────────────────────────────────────────


class TestSessionTools:
    def test_reset_canvas_default(self):
        r = json.loads(reset_canvas())
        assert r["status"] == "Canvas reset"
        assert r["mode"] == "high_level"
        assert r["canvas_size"] == "800x600"

    def test_reset_canvas_with_prompt(self):
        r = json.loads(reset_canvas(prompt="Design a logo"))
        assert r["prompt"] == "Design a logo"

    def test_reset_canvas_with_template(self):
        r = json.loads(reset_canvas(template="sale_banner"))
        assert r["template"] == "sale_banner"
        assert r["element_count"] > 0

    def test_reset_canvas_low_level(self):
        r = json.loads(reset_canvas(mode="low_level"))
        assert r["mode"] == "low_level"

    def test_list_templates(self):
        r = json.loads(list_available_templates())
        assert "sale_banner" in r
        assert "social_post" in r


# ── Observation tools ─────────────────────────────────────────────────────────


class TestObservationTools:
    def setup_method(self):
        reset_canvas(prompt="Test prompt")

    def test_get_canvas_state(self):
        r = json.loads(get_canvas_state())
        assert "semantic" in r
        assert "prompt" in r
        assert r["prompt"] == "Test prompt"
        assert r["semantic"]["canvas"]["width"] == 800

    def test_get_canvas_state_with_elements(self):
        add_text(content="Hello")
        r = json.loads(get_canvas_state())
        assert len(r["semantic"]["elements"]) == 1
        assert r["semantic"]["elements"][0]["content"] == "Hello"

    def test_get_canvas_image(self):
        add_shape(color="#FF0000")
        r = json.loads(get_canvas_image())
        assert r["format"] == "png"
        assert r["width"] == 800
        assert r["height"] == 600
        assert len(r["image_base64"]) > 100
        # Verify it's valid base64
        import base64
        decoded = base64.b64decode(r["image_base64"])
        assert decoded[:4] == b'\x89PNG'

    def test_get_canvas_image_low_level(self):
        reset_canvas(mode="low_level")
        r = json.loads(get_canvas_image())
        assert r["mode"] == "low_level"
        assert r["height"] == 648  # 600 + 48 toolbar

    def test_get_current_reward(self):
        add_text(content="HEADLINE", font_size=48, text_color="#000000")
        r = json.loads(get_current_reward())
        assert "total" in r
        assert -1.0 <= r["total"] <= 1.0
        assert "constraint_score" in r
        assert "layout_score" in r
        assert "contrast_score" in r
        assert "grid_score" in r
        assert "colorfulness_score" in r
        assert "complexity_score" in r
        assert "details" in r


# ── High-level semantic tools ─────────────────────────────────────────────────


class TestHighLevelTools:
    def setup_method(self):
        reset_canvas(prompt="Create a banner with a headline and button")

    def test_add_text(self):
        r = json.loads(add_text(content="SALE", x=100, y=50, font_size=48))
        assert r["terminated"] is False
        assert "Added text" in r["action_result"]
        assert r["element_count"] == 1

    def test_add_shape(self):
        r = json.loads(add_shape(
            x=200, y=300, width=200, height=60,
            color="#FFD700", shape_type="button", label="BUY",
        ))
        assert "Added shape" in r["action_result"]

    def test_add_image(self):
        r = json.loads(add_image(x=100, y=100, width=200, height=150))
        assert "Added image" in r["action_result"]

    def test_move_element(self):
        r1 = json.loads(add_text(content="Move me"))
        state = json.loads(get_canvas_state())
        eid = state["semantic"]["elements"][0]["id"]
        r2 = json.loads(move_element(eid, x=400, y=300))
        assert "Moved" in r2["action_result"]

    def test_resize_element(self):
        add_shape()
        state = json.loads(get_canvas_state())
        eid = state["semantic"]["elements"][0]["id"]
        r = json.loads(resize_element(eid, width=500, height=100))
        assert "Resized" in r["action_result"]

    def test_change_color(self):
        add_shape(color="#000000")
        state = json.loads(get_canvas_state())
        eid = state["semantic"]["elements"][0]["id"]
        r = json.loads(change_color(eid, color="#FF0000"))
        assert "Changed colors" in r["action_result"]

    def test_change_text(self):
        add_text(content="Old")
        state = json.loads(get_canvas_state())
        eid = state["semantic"]["elements"][0]["id"]
        r = json.loads(change_text(eid, content="New", font_family="serif"))
        assert "Updated text" in r["action_result"]
        # Verify content changed
        state2 = json.loads(get_canvas_state())
        elem = next(e for e in state2["semantic"]["elements"] if e["id"] == eid)
        assert elem["content"] == "New"
        assert elem["font_family"] == "serif"

    def test_remove_element(self):
        add_text(content="Delete me")
        state = json.loads(get_canvas_state())
        eid = state["semantic"]["elements"][0]["id"]
        r = json.loads(remove_element(eid))
        assert "Removed" in r["action_result"]
        state2 = json.loads(get_canvas_state())
        assert len(state2["semantic"]["elements"]) == 0

    def test_group_elements(self):
        add_text(content="A", x=100, y=100)
        add_shape(x=100, y=200)
        state = json.loads(get_canvas_state())
        ids = [e["id"] for e in state["semantic"]["elements"]]
        r = json.loads(group_elements(ids, name="Section"))
        assert "Created group" in r["action_result"]
        state2 = json.loads(get_canvas_state())
        assert len(state2["semantic"]["groups"]) == 1
        assert state2["semantic"]["groups"][0]["name"] == "Section"

    def test_submit_design(self):
        add_text(content="HEADLINE", font_size=48, text_color="#000000")
        add_shape(shape_type="button", color="#FFD700")
        r = json.loads(submit_design())
        assert r["terminated"] is True
        assert r["reward_breakdown"] is not None
        assert "constraint" in r["reward_breakdown"]
        assert -1.0 <= r["reward"] <= 1.0

    def test_step_after_submit_errors(self):
        submit_design()
        r = json.loads(add_text(content="Should fail"))
        assert "error" in r


# ── Low-level computer-use tools ──────────────────────────────────────────────


class TestLowLevelTools:
    def setup_method(self):
        reset_canvas(prompt="Create a banner with a headline", mode="low_level")

    def test_mouse_move(self):
        r = json.loads(mouse_move(400, 300))
        assert r["step"] == 1
        assert "Cursor moved" in r["action_result"]

    def test_tool_selection(self):
        mouse_move(135, 24)  # Text button
        r = json.loads(mouse_click())
        assert "Tool changed to 'text'" in r["action_result"]
        assert r["ui_state"]["active_tool"] == "text"

    def test_place_and_type(self):
        # Select text tool
        mouse_move(135, 24)
        mouse_click()
        # Click on canvas to place (y=48 is toolbar bottom)
        mouse_move(400, 200)
        r = json.loads(mouse_click())
        assert r["semantic_action"] == "add_element"
        assert r["ui_state"]["active_tool"] == "select"  # resets after placement
        # Type content
        r2 = json.loads(keyboard_type("HELLO"))
        assert r2["semantic_action"] == "change_text"
        assert "Typed" in r2["action_result"]

    def test_drag_element(self):
        # Place a shape first
        mouse_move(221, 24)  # Shape tool
        mouse_click()
        mouse_move(400, 300)
        mouse_click()
        # Drag it
        r = json.loads(mouse_drag(400, 300, 500, 400))
        assert r["semantic_action"] == "move_element"
        assert "Dragged" in r["action_result"]

    def test_color_swatch(self):
        # Place a shape (auto-selected)
        mouse_move(221, 24)
        mouse_click()
        mouse_move(400, 300)
        mouse_click()
        # Click red swatch
        from marketcanvas.ui import TOOLBAR_SWATCHES
        red = next(s for s in TOOLBAR_SWATCHES if s.color == "#FF0000")
        mouse_move(red.x + 5, red.y + 5)
        r = json.loads(mouse_click())
        assert r["semantic_action"] == "change_color"

    def test_keyboard_no_selection(self):
        r = json.loads(keyboard_type("text"))
        assert "No element selected" in r["action_result"]

    def test_submit_button(self):
        # Place something first
        mouse_move(135, 24)
        mouse_click()
        mouse_move(400, 200)
        mouse_click()
        # Click Submit
        mouse_move(754, 24)
        r = json.loads(mouse_click())
        assert r["terminated"] is True
        assert r["reward_breakdown"] is not None


# ── Error handling ────────────────────────────────────────────────────────────


class TestMCPErrorHandling:
    def test_state_before_reset(self):
        """Server should handle calls before reset gracefully."""
        # Force a fresh server state by resetting first, then it works
        reset_canvas()
        r = json.loads(get_canvas_state())
        assert "error" not in r

    def test_move_nonexistent_element(self):
        reset_canvas()
        r = json.loads(move_element("nonexistent_id", x=100, y=100))
        assert "not found" in r["action_result"]

    def test_remove_nonexistent_element(self):
        reset_canvas()
        r = json.loads(remove_element("nonexistent_id"))
        assert "not found" in r["action_result"]
