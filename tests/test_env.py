"""Tests for the MarketCanvasEnv gymnasium wrapper."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from marketcanvas import MarketCanvasEnv


class TestEnvLifecycle:
    def test_reset_returns_obs(self):
        env = MarketCanvasEnv()
        obs, info = env.reset(options={"prompt": "Test prompt"})
        assert obs["prompt"] == "Test prompt"
        assert obs["step"] == 0
        assert obs["semantic"]["canvas"]["width"] == 800

    def test_step_increments(self):
        env = MarketCanvasEnv()
        env.reset()
        obs, reward, term, trunc, info = env.step(
            {"action": "add_element", "element_type": "text", "content": "Hi"}
        )
        assert obs["step"] == 1
        # Delta reward shaping: adding an element changes the potential
        assert isinstance(reward, float)
        assert "delta" in info
        assert "potential" in info
        assert not term
        assert not trunc

    def test_submit_terminates(self):
        env = MarketCanvasEnv()
        env.reset()
        env.step({"action": "add_element", "element_type": "text", "content": "Hi"})
        obs, reward, term, trunc, info = env.step({"action": "submit"})
        assert term is True
        assert "reward_breakdown" in info
        assert "grid" in info["reward_breakdown"]
        assert "colorfulness" in info["reward_breakdown"]
        assert "complexity" in info["reward_breakdown"]

    def test_truncation_at_max_steps(self):
        env = MarketCanvasEnv(max_steps=3)
        env.reset()
        for _ in range(2):
            env.step({"action": "add_element", "element_type": "shape"})
        obs, reward, term, trunc, info = env.step(
            {"action": "add_element", "element_type": "shape"}
        )
        assert trunc is True
        assert "reward_breakdown" in info

    def test_step_after_done_raises(self):
        env = MarketCanvasEnv()
        env.reset()
        env.step({"action": "submit"})
        with pytest.raises(RuntimeError):
            env.step({"action": "add_element", "element_type": "shape"})

    def test_invalid_action(self):
        env = MarketCanvasEnv()
        env.reset()
        obs, reward, term, trunc, info = env.step({"action": "fly_to_moon"})
        assert "Unknown action" in info["action_result"]

    def test_render_rgb_array(self):
        env = MarketCanvasEnv(render_mode="rgb_array")
        env.reset()
        env.step({"action": "add_element", "element_type": "shape", "color": "#FF0000"})
        arr = env.render()
        assert arr is not None
        assert arr.shape == (600, 800, 3)


class TestEnvTemplates:
    def test_reset_with_template(self):
        env = MarketCanvasEnv()
        obs, _ = env.reset(options={
            "prompt": "Edit this sale banner",
            "template": "sale_banner",
        })
        assert obs["semantic"]["canvas"]["width"] == 800
        assert len(obs["semantic"]["elements"]) > 0

    def test_template_has_groups_key(self):
        env = MarketCanvasEnv()
        obs, _ = env.reset(options={"template": "social_post"})
        assert "groups" in obs["semantic"]


class TestEnvNewActions:
    def test_set_opacity(self):
        env = MarketCanvasEnv()
        env.reset()
        obs, *_ = env.step(
            {"action": "add_element", "element_type": "shape"}
        )
        eid = obs["semantic"]["elements"][-1]["id"]
        obs2, *_ = env.step({"action": "set_opacity", "element_id": eid, "opacity": 0.5})
        elem = next(e for e in obs2["semantic"]["elements"] if e["id"] == eid)
        assert elem["opacity"] == 0.5

    def test_set_rotation(self):
        env = MarketCanvasEnv()
        env.reset()
        obs, *_ = env.step(
            {"action": "add_element", "element_type": "text", "content": "Tilted"}
        )
        eid = obs["semantic"]["elements"][-1]["id"]
        obs2, *_ = env.step({"action": "set_rotation", "element_id": eid, "rotation": 15})
        elem = next(e for e in obs2["semantic"]["elements"] if e["id"] == eid)
        assert elem["rotation"] == 15.0

    def test_set_border(self):
        env = MarketCanvasEnv()
        env.reset()
        obs, *_ = env.step({"action": "add_element", "element_type": "shape"})
        eid = obs["semantic"]["elements"][-1]["id"]
        env.step({
            "action": "set_border", "element_id": eid,
            "border_color": "#FF0000", "border_width": 3,
        })
        elem = env.canvas.get_element(eid)
        assert elem.border_color == "#FF0000"
        assert elem.border_width == 3.0

    def test_set_shadow(self):
        env = MarketCanvasEnv()
        env.reset()
        obs, *_ = env.step({"action": "add_element", "element_type": "shape"})
        eid = obs["semantic"]["elements"][-1]["id"]
        env.step({
            "action": "set_shadow", "element_id": eid,
            "shadow_color": "#000000", "shadow_blur": 8,
        })
        elem = env.canvas.get_element(eid)
        assert elem.has_shadow
        assert elem.shadow_blur == 8.0

    def test_change_text_font_family(self):
        env = MarketCanvasEnv()
        env.reset()
        obs, *_ = env.step(
            {"action": "add_element", "element_type": "text", "content": "Hi"}
        )
        eid = obs["semantic"]["elements"][-1]["id"]
        obs2, *_ = env.step({
            "action": "change_text", "element_id": eid,
            "font_family": "serif", "font_weight": "bold", "text_align": "center",
        })
        elem = next(e for e in obs2["semantic"]["elements"] if e["id"] == eid)
        assert elem["font_family"] == "serif"
        assert elem["font_weight"] == "bold"
        assert elem["text_align"] == "center"

    def test_invalid_font_family_rejected(self):
        env = MarketCanvasEnv()
        env.reset()
        obs, *_ = env.step(
            {"action": "add_element", "element_type": "text", "content": "Hi"}
        )
        eid = obs["semantic"]["elements"][-1]["id"]
        _, _, _, _, info = env.step({
            "action": "change_text", "element_id": eid,
            "font_family": "comic_sans",
        })
        assert "Invalid font_family" in info["action_result"]

    def test_group_and_move(self):
        env = MarketCanvasEnv()
        env.reset()
        obs1, *_ = env.step(
            {"action": "add_element", "element_type": "text",
             "content": "A", "x": 100, "y": 100}
        )
        id_a = obs1["semantic"]["elements"][-1]["id"]
        obs2, *_ = env.step(
            {"action": "add_element", "element_type": "shape",
             "x": 100, "y": 200, "width": 80, "height": 40}
        )
        id_b = obs2["semantic"]["elements"][-1]["id"]
        obs3, *_ = env.step({
            "action": "group_elements",
            "element_ids": [id_a, id_b],
            "name": "Section",
        })
        # Find the group
        groups = obs3["semantic"]["groups"]
        assert len(groups) == 1
        gid = groups[0]["group_id"]
        # Move the group
        env.step({"action": "move_group", "element_id": gid, "x": 0, "y": 0})
        # Children should have shifted — first child is at GROUP_PADDING inside group
        a = env.canvas.get_element(id_a)
        from marketcanvas.constants import GROUP_PADDING
        assert a.x == GROUP_PADDING
        assert a.y == GROUP_PADDING
