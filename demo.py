#!/usr/bin/env python3
"""MarketCanvas-Env Demo Script.

Demonstrates the reward function's behavior across 12 scenarios:
  1–8:   High-level action demos (good design, template, clipping, etc.)
  9–11:  Complexity and edge cases (minimal, rich, empty)
  12:    Low-level computer-use mode (mouse + keyboard actions)

Usage:
    python demo.py
"""

from __future__ import annotations

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from marketcanvas import MarketCanvasEnv, save_png, list_templates
from marketcanvas.constants import SAMPLE_ASSETS


def _print_header(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}\n")


def _run_episode(
    env: MarketCanvasEnv,
    actions: list[dict],
    png_path: str,
    description: str = "",
    prompt: str = "",
) -> None:
    """Run a sequence of actions, print results, save PNG."""
    if prompt:
        print(f"  Prompt: {prompt}\n")
    if description:
        print(f"  {description}\n")

    for i, action in enumerate(actions):
        obs, reward, terminated, truncated, info = env.step(action)
        action_name = action["action"]
        result_msg = info.get("action_result", "")
        print(f"  Step {i + 1:2d}: {action_name:22s} → {result_msg}")

        if terminated or truncated:
            print(f"\n  {'─' * 60}")
            print(f"  Episode finished! ({'terminated' if terminated else 'truncated'})")
            print(f"  Final score: {info.get('potential', 'N/A')}")

            bd = info.get("reward_breakdown", {})
            print(f"\n  Reward breakdown:")
            print(f"    Constraint:    {bd.get('constraint', 'N/A')}")
            print(f"    Layout:        {bd.get('layout', 'N/A')}")
            print(f"    Contrast:      {bd.get('contrast', 'N/A')}")
            print(f"    Grid:          {bd.get('grid', 'N/A')}")
            print(f"    Colorfulness:  {bd.get('colorfulness', 'N/A')}")
            print(f"    Complexity:    {bd.get('complexity', 'N/A')}")
            print(f"\n  Details:")
            print(json.dumps(bd.get("details", {}), indent=4))

    save_png(env.canvas, png_path)
    print(f"\n  Saved: {png_path}")


# ── 1. Well-designed banner ───────────────────────────────────────────────────


def demo_good_design() -> None:
    _print_header("Demo 1: Well-Designed Banner (all scores high)")

    prompt = (
        "Create a Summer Sale email banner with a headline, "
        "a yellow CTA button, and good contrast"
    )
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    _run_episode(env, [
        {"action": "add_element", "element_type": "shape",
         "x": 0, "y": 0, "width": 800, "height": 600,
         "color": "#1A1A2E", "shape_type": "rectangle"},
        {"action": "add_element", "element_type": "text",
         "content": "SUMMER SALE", "x": 200, "y": 120, "width": 400, "height": 60,
         "font_size": 48, "text_color": "#FFFFFF",
         "font_family": "display", "font_weight": "bold", "text_align": "center"},
        {"action": "add_element", "element_type": "text",
         "content": "Up to 50% off everything", "x": 220, "y": 220,
         "width": 360, "height": 40, "font_size": 24, "text_color": "#CCCCCC",
         "font_family": "sans", "text_align": "center"},
        {"action": "add_element", "element_type": "shape",
         "shape_type": "button", "x": 300, "y": 340,
         "width": 200, "height": 60, "color": "#FFD700",
         "label": "SHOP NOW", "label_color": "#000000", "border_radius": 8.0},
        {"action": "add_element", "element_type": "image",
         "x": 580, "y": 420, "width": 160, "height": 120,
         "color": "#E94560", "border_radius": 12.0, "shadow_color": "#000000",
         "src": SAMPLE_ASSETS["sunset"]},
        {"action": "submit"},
    ], "demo_1_good.png",
       prompt=prompt)


# ── 2. Template editing ──────────────────────────────────────────────────────


def demo_template_edit() -> None:
    _print_header("Demo 2: Template Editing (sale_banner)")

    prompt = "Edit the sale banner: change headline to FLASH SALE and make CTA red"
    env = MarketCanvasEnv()
    obs, _ = env.reset(options={"prompt": prompt, "template": "sale_banner"})

    print(f"  Starting elements: {len(obs['semantic']['elements'])}\n")

    elems = obs["semantic"]["elements"]
    headline_id = next(
        e["id"] for e in elems
        if e["element_type"] == "text" and e["font_size"] >= 30
    )
    button_id = next(
        e["id"] for e in elems
        if e["element_type"] == "shape" and e.get("shape_type") == "button"
    )

    _run_episode(env, [
        {"action": "change_text", "element_id": headline_id,
         "content": "FLASH SALE", "font_size": 40},
        {"action": "change_color", "element_id": button_id, "color": "#FF3333"},
        {"action": "change_text", "element_id": button_id, "label": "BUY NOW"},
        {"action": "set_border", "element_id": button_id,
         "border_color": "#CC0000", "border_width": 2},
        {"action": "group_elements",
         "element_ids": [headline_id, button_id], "name": "CTA Section"},
        {"action": "submit"},
    ], "demo_2_template.png",
       prompt=prompt)


# ── 3. Text clipping ─────────────────────────────────────────────────────────


def demo_text_clipping() -> None:
    _print_header("Demo 3: Text Clipping Penalty")

    prompt = "Create a banner with a headline and a CTA button"
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    _run_episode(env, [
        {"action": "add_element", "element_type": "shape",
         "x": 0, "y": 0, "width": 800, "height": 600,
         "color": "#2D2D2D", "shape_type": "rectangle"},
        # Headline bbox far too small for rendered text
        {"action": "add_element", "element_type": "text",
         "content": "AMAZING SUMMER DEALS", "x": 100, "y": 150,
         "width": 150, "height": 20,
         "font_size": 48, "text_color": "#FFFFFF",
         "font_family": "display", "font_weight": "bold"},
        {"action": "add_element", "element_type": "shape",
         "shape_type": "button", "x": 300, "y": 350,
         "width": 200, "height": 60, "color": "#FF6600",
         "label": "SHOP NOW", "label_color": "#FFFFFF", "border_radius": 8.0},
        {"action": "submit"},
    ], "demo_3_clipping.png",
       description="Text bounding box (150×20) is too small for 48pt bold text.\n"
                   "  Expect: text_clip_ratio = 0.0, layout score drops.",
       prompt=prompt)


# ── 4. Poor contrast ─────────────────────────────────────────────────────────


def demo_poor_contrast() -> None:
    _print_header("Demo 4: Poor Contrast (WCAG failure)")

    prompt = "Create a banner with a headline and good contrast"
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    _run_episode(env, [
        # Light yellow background
        {"action": "add_element", "element_type": "shape",
         "x": 0, "y": 0, "width": 800, "height": 600,
         "color": "#FFFFDD", "shape_type": "rectangle"},
        # White text on light yellow — terrible contrast
        {"action": "add_element", "element_type": "text",
         "content": "CAN YOU READ THIS?", "x": 150, "y": 200,
         "width": 500, "height": 60, "font_size": 40,
         "text_color": "#FFFFEE",
         "font_family": "sans", "font_weight": "bold", "text_align": "center"},
        # Light gray subtext — also bad
        {"action": "add_element", "element_type": "text",
         "content": "Probably not", "x": 250, "y": 320,
         "width": 300, "height": 40, "font_size": 24,
         "text_color": "#EEEEDD",
         "font_family": "sans", "text_align": "center"},
        {"action": "submit"},
    ], "demo_4_contrast.png",
       description="White/cream text on light yellow background.\n"
                   "  Expect: contrast_score = 0.0 (both texts fail WCAG AA).",
       prompt=prompt)


# ── 5. Overlapping content ────────────────────────────────────────────────────


def demo_overlap() -> None:
    _print_header("Demo 5: Overlapping Content Elements")

    prompt = "Create a banner with a headline"
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    _run_episode(env, [
        {"action": "add_element", "element_type": "shape",
         "x": 0, "y": 0, "width": 800, "height": 600,
         "color": "#1B1B3A", "shape_type": "rectangle"},
        # All three content elements overlap at nearly the same position
        {"action": "add_element", "element_type": "text",
         "content": "TITLE", "x": 200, "y": 250,
         "width": 400, "height": 60, "font_size": 48,
         "text_color": "#FFFFFF", "font_family": "display", "font_weight": "bold"},
        {"action": "add_element", "element_type": "shape",
         "shape_type": "button", "x": 220, "y": 260,
         "width": 300, "height": 50, "color": "#FF4444",
         "label": "CLICK ME", "label_color": "#FFFFFF"},
        {"action": "add_element", "element_type": "image",
         "x": 230, "y": 240,
         "width": 250, "height": 80, "color": "#44FF44"},
        {"action": "submit"},
    ], "demo_5_overlap.png",
       description="Three content elements stacked at nearly the same position.\n"
                   "  Expect: non_overlap_ratio = 0.0 (all pairs overlap).",
       prompt=prompt)


# ── 6. Monotone design ───────────────────────────────────────────────────────


def demo_monotone() -> None:
    _print_header("Demo 6: Monotone Design (colorfulness penalty)")

    prompt = "Create a banner with a headline and a CTA button"
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    _run_episode(env, [
        # Everything is gray
        {"action": "add_element", "element_type": "shape",
         "x": 0, "y": 0, "width": 800, "height": 600,
         "color": "#808080", "shape_type": "rectangle"},
        {"action": "add_element", "element_type": "text",
         "content": "GRAY ON GRAY", "x": 200, "y": 200,
         "width": 400, "height": 60, "font_size": 40,
         "text_color": "#404040",
         "font_family": "sans", "font_weight": "bold", "text_align": "center"},
        {"action": "add_element", "element_type": "shape",
         "shape_type": "button", "x": 300, "y": 350,
         "width": 200, "height": 60, "color": "#606060",
         "label": "MEH", "label_color": "#A0A0A0"},
        {"action": "submit"},
    ], "demo_6_monotone.png",
       description="All elements are shades of gray — no color variety.\n"
                   "  Expect: colorfulness_score low (CFN near 0).",
       prompt=prompt)


# ── 7. Missing constraints ───────────────────────────────────────────────────


def demo_missing_constraints() -> None:
    _print_header("Demo 7: Missing Constraints")

    prompt = (
        "Create a banner with a headline, a red CTA button, "
        "an image, and good contrast"
    )
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    _run_episode(env, [
        # Only add a single small shape — nothing the prompt asks for
        {"action": "add_element", "element_type": "shape",
         "x": 350, "y": 250, "width": 100, "height": 100,
         "color": "#3366FF", "shape_type": "rectangle", "border_radius": 50.0},
        {"action": "submit"},
    ], "demo_7_missing.png",
       description="Prompt asks for headline, red button, image, and contrast.\n"
                   "  Agent only adds a blue rectangle.\n"
                   "  Expect: constraint_score very low (most requirements unmet).",
       prompt=prompt)


# ── 8. Grid-aligned layout ───────────────────────────────────────────────────


def demo_grid_aligned() -> None:
    _print_header("Demo 8: Grid-Aligned Layout (high grid score)")

    prompt = "Create a banner with a headline and a CTA button"
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    _run_episode(env, [
        # Background
        {"action": "add_element", "element_type": "shape",
         "x": 0, "y": 0, "width": 800, "height": 600,
         "color": "#0D1B2A", "shape_type": "rectangle"},
        # All content on 20px grid with consistent 40px vertical gaps
        {"action": "add_element", "element_type": "text",
         "content": "PREMIUM OFFER", "x": 180, "y": 140,
         "width": 440, "height": 60, "font_size": 44,
         "text_color": "#FFFFFF",
         "font_family": "display", "font_weight": "bold", "text_align": "center"},
        {"action": "add_element", "element_type": "text",
         "content": "Limited time only", "x": 260, "y": 240,
         "width": 280, "height": 40, "font_size": 22,
         "text_color": "#8899AA",
         "font_family": "sans", "text_align": "center"},
        {"action": "add_element", "element_type": "shape",
         "shape_type": "button", "x": 280, "y": 320,
         "width": 240, "height": 60, "color": "#E63946",
         "label": "GET STARTED", "label_color": "#FFFFFF",
         "border_radius": 6.0},
        {"action": "add_element", "element_type": "image",
         "x": 300, "y": 420, "width": 200, "height": 120,
         "color": "#457B9D", "border_radius": 8.0,
         "src": SAMPLE_ASSETS["nature"]},
        {"action": "submit"},
    ], "demo_8_grid.png",
       description="All elements placed at multiples of 20px with uniform spacing.\n"
                   "  Expect: grid snap_ratio = 1.0 and high spacing_consistency.",
       prompt=prompt)


# ── 9. Minimal design (complexity penalty) ────────────────────────────────────


def demo_minimal() -> None:
    _print_header("Demo 9: Minimal Design (complexity penalty)")

    prompt = "Create a banner with a headline"
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    _run_episode(env, [
        # A single centered black text on white canvas — technically "correct"
        {"action": "add_element", "element_type": "text",
         "content": "HELLO WORLD", "x": 250, "y": 270,
         "width": 300, "height": 60, "font_size": 40,
         "text_color": "#000000",
         "font_family": "sans", "font_weight": "bold", "text_align": "center"},
        {"action": "submit"},
    ], "demo_9_minimal.png",
       description="Single text element on blank white canvas. Satisfies the\n"
                   "  constraint, but complexity is very low (1 element, 1 type,\n"
                   "  tiny coverage). This is the exploit we want to prevent.",
       prompt=prompt)


# ── 10. Rich design (complexity rewarded) ─────────────────────────────────────


def demo_rich() -> None:
    _print_header("Demo 10: Rich Design (complexity rewarded)")

    prompt = "Create a banner with a headline and a CTA button and an image"
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    _run_episode(env, [
        # Dark background
        {"action": "add_element", "element_type": "shape",
         "x": 0, "y": 0, "width": 800, "height": 600,
         "color": "#0B0C10", "shape_type": "rectangle"},
        # Hero image
        {"action": "add_element", "element_type": "image",
         "x": 40, "y": 40, "width": 340, "height": 520,
         "color": "#1F2833", "border_radius": 12.0,
         "src": SAMPLE_ASSETS["product_spotlight"]},
        # Headline
        {"action": "add_element", "element_type": "text",
         "content": "NEW SEASON", "x": 420, "y": 100,
         "width": 340, "height": 60, "font_size": 44,
         "text_color": "#FFFFFF",
         "font_family": "display", "font_weight": "bold", "text_align": "left"},
        # Subtitle
        {"action": "add_element", "element_type": "text",
         "content": "Collection 2025", "x": 420, "y": 180,
         "width": 300, "height": 40, "font_size": 22,
         "text_color": "#66FCF1",
         "font_family": "sans", "text_align": "left"},
        # Body text
        {"action": "add_element", "element_type": "text",
         "content": "Explore the latest trends", "x": 420, "y": 260,
         "width": 340, "height": 40, "font_size": 18,
         "text_color": "#C5C6C7",
         "font_family": "sans", "text_align": "left"},
        # CTA button
        {"action": "add_element", "element_type": "shape",
         "shape_type": "button", "x": 420, "y": 340,
         "width": 200, "height": 55, "color": "#66FCF1",
         "label": "SHOP NOW", "label_color": "#0B0C10",
         "border_radius": 6.0},
        # Decorative accent
        {"action": "add_element", "element_type": "shape",
         "shape_type": "rectangle", "x": 420, "y": 440,
         "width": 120, "height": 4, "color": "#45A29E"},
        {"action": "submit"},
    ], "demo_10_rich.png",
       description="7 content elements (3 text, 2 shape, 1 image + accent),\n"
                   "  good coverage, all 3 element types present.\n"
                   "  Expect: complexity_score close to 1.0.",
       prompt=prompt)


# ── 11. Empty canvas ──────────────────────────────────────────────────────────


def demo_empty() -> None:
    _print_header("Demo 11: Empty Canvas (immediate submit)")

    prompt = "Create a banner with a headline, a CTA button, and an image"
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    _run_episode(env, [
        {"action": "submit"},
    ], "demo_11_empty.png",
       description="Submit immediately with no actions at all.\n"
                   "  Expect: constraint=0.0, complexity=0.0, very negative reward.",
       prompt=prompt)


# ── 12. Low-level (computer-use) mode ─────────────────────────────────────────


def demo_low_level() -> None:
    _print_header("Demo 12: Low-Level Computer Use (mouse + keyboard)")

    from marketcanvas.constants import TOOLBAR_HEIGHT

    prompt = "Create a banner with a headline and a CTA button"
    env = MarketCanvasEnv(action_mode="low_level", render_mode="rgb_array")
    env.reset(options={"prompt": prompt})

    print(f"  Prompt: {prompt}")
    print(f"  Action mode: low_level (mouse_move, click, drag, type)")
    print(f"  Composite image: {env.canvas_width}×{env.canvas_height + TOOLBAR_HEIGHT}")
    print(f"  This demo uses pixel-level actions that a VLM agent would learn.\n")

    TB = TOOLBAR_HEIGHT  # canvas y-offset

    actions = [
        # 1. Select Text tool
        {"action": "mouse_move", "x": 135, "y": 24},
        {"action": "mouse_click"},
        # 2. Click on canvas to place text at (400, 150)
        {"action": "mouse_move", "x": 400, "y": TB + 150},
        {"action": "mouse_click"},
        # 3. Type headline content
        {"action": "keyboard_type", "text": "SUMMER SALE"},
        # 4. Select the yellow color swatch
        {"action": "mouse_move", "x": 490, "y": 24},
        {"action": "mouse_click"},
        # 5. Select Shape tool
        {"action": "mouse_move", "x": 221, "y": 24},
        {"action": "mouse_click"},
        # 6. Place a button at (400, 350)
        {"action": "mouse_move", "x": 400, "y": TB + 350},
        {"action": "mouse_click"},
        # 7. Type button label
        {"action": "keyboard_type", "text": "SHOP NOW"},
        # 8. Drag the button to center it better
        {"action": "mouse_drag",
         "start_x": 400, "start_y": TB + 350,
         "end_x": 400, "end_y": TB + 380},
        # 9. Click Submit button
        {"action": "mouse_move", "x": 754, "y": 24},
        {"action": "mouse_click"},
    ]

    for i, action in enumerate(actions):
        obs, reward, terminated, truncated, info = env.step(action)
        action_name = action["action"]
        result_msg = info.get("action_result", "")
        semantic = info.get("semantic_action", "")
        sem_str = f" [→ {semantic}]" if semantic else ""
        print(f"  Step {i + 1:2d}: {action_name:15s}{sem_str:20s} → {result_msg}")

        if terminated or truncated:
            print(f"\n  {'─' * 60}")
            print(f"  Episode finished! ({'terminated' if terminated else 'truncated'})")
            print(f"  Final score: {info.get('potential', 'N/A')}")

            bd = info.get("reward_breakdown", {})
            print(f"\n  Reward breakdown:")
            print(f"    Constraint:    {bd.get('constraint', 'N/A')}")
            print(f"    Layout:        {bd.get('layout', 'N/A')}")
            print(f"    Contrast:      {bd.get('contrast', 'N/A')}")
            print(f"    Grid:          {bd.get('grid', 'N/A')}")
            print(f"    Colorfulness:  {bd.get('colorfulness', 'N/A')}")
            print(f"    Complexity:    {bd.get('complexity', 'N/A')}")

    # Save composite (with toolbar + cursor)
    from PIL import Image
    composite = Image.fromarray(env.render())
    composite.save("demo_12_lowlevel.png")
    # Also save just the canvas for reward comparison
    save_png(env.canvas, "demo_12_canvas.png")
    print(f"\n  Saved: demo_12_lowlevel.png (composite), demo_12_canvas.png (canvas only)")


# ══════════════════════════════════════════════════════════════════════════════
#  REWARD IMPROVEMENT DEMOS (13–18)
#  These demonstrate the specific exploits that the reward improvements block.
# ══════════════════════════════════════════════════════════════════════════════


# ── 13. Delta reward shaping ──────────────────────────────────────────────────


def demo_delta_shaping() -> None:
    _print_header("Demo 13: Delta Reward Shaping (step-by-step signal)")

    prompt = "Create a banner with a headline and a CTA button"
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    print(f"  Prompt: {prompt}")
    print(f"  Each step shows the delta improvement + step penalty.\n")

    actions = [
        {"action": "add_element", "element_type": "shape",
         "x": 0, "y": 0, "width": 800, "height": 600,
         "color": "#1A1A2E", "shape_type": "rectangle"},
        {"action": "add_element", "element_type": "text",
         "content": "SALE", "x": 200, "y": 140, "width": 400, "height": 60,
         "font_size": 48, "text_color": "#FFFFFF",
         "font_family": "display", "font_weight": "bold", "text_align": "center"},
        {"action": "add_element", "element_type": "shape",
         "shape_type": "button", "x": 300, "y": 340,
         "width": 200, "height": 60, "color": "#FFD700",
         "label": "SHOP NOW", "label_color": "#000000", "border_radius": 8.0},
        # A no-op move that wastes a step — should show negative reward (penalty only)
        {"action": "move_element", "element_id": "__nonexistent__", "x": 0, "y": 0},
        {"action": "submit"},
    ]

    for i, action in enumerate(actions):
        obs, reward, terminated, truncated, info = env.step(action)
        delta = info.get("delta", 0)
        potential = info.get("potential", "?")
        action_name = action["action"]
        print(f"  Step {i+1}: {action_name:20s} reward={reward:+.4f} "
              f"(delta={delta:+.4f}, penalty=-0.01) potential={potential}")

        if terminated:
            print(f"\n  Key insight: each productive action gets positive reward,")
            print(f"  wasted actions get negative reward (penalty only).")
    save_png(env.canvas, "demo_13_delta.png")
    print(f"\n  Saved: demo_13_delta.png")


# ── 14. Rainbow palette exploit ───────────────────────────────────────────────


def demo_rainbow() -> None:
    _print_header("Demo 16: Palette Constraint (blocks rainbow CFN exploit)")

    prompt = "Create a banner with a headline"
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    print(f"  Prompt: {prompt}")
    print(f"  Adding 10 different-colored rectangles to inflate CFN.")
    print(f"  Old: high colorfulness score (exploit!).")
    print(f"  New: palette penalty for >6 distinct colors.\n")

    rainbow = [
        "#FF0000", "#FF7700", "#FFFF00", "#00FF00", "#0077FF",
        "#0000FF", "#8800FF", "#FF00FF", "#00FFFF", "#FF0077",
    ]
    actions = []
    for i, color in enumerate(rainbow):
        actions.append({
            "action": "add_element", "element_type": "shape",
            "x": 40 + i * 72, "y": 200, "width": 60, "height": 200,
            "color": color, "shape_type": "rectangle",
        })
    actions.append({"action": "add_element", "element_type": "text",
                    "content": "RAINBOW", "x": 250, "y": 100,
                    "width": 300, "height": 60, "font_size": 48,
                    "text_color": "#000000", "font_family": "display"})
    actions.append({"action": "submit"})

    for i, action in enumerate(actions):
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            bd = info.get("reward_breakdown", {})
            cf = bd.get("details", {}).get("colorfulness", {})
            print(f"  CFN metric: {cf.get('cfn', '?')}")
            print(f"  Palette colors: {cf.get('palette_colors', '?')} (max: {cf.get('max_palette', '?')})")
            print(f"  Palette penalty: {cf.get('palette_score', '?')}")
            print(f"  Colorfulness score: {bd.get('colorfulness', '?')}")
            print(f"  Final score: {info.get('potential', '?')}")
    save_png(env.canvas, "demo_14_rainbow.png")
    print(f"\n  Saved: demo_14_rainbow.png")


# ── 15. Center of mass vs naive centering ─────────────────────────────────────


def demo_center_of_mass() -> None:
    _print_header("Demo 17: Center of Mass (lopsided layout penalty)")

    prompt = "Create a banner with a headline"
    env = MarketCanvasEnv()
    env.reset(options={"prompt": prompt})

    print(f"  Prompt: {prompt}")
    print(f"  All elements crammed into the top-left corner.")
    print(f"  Old centering: each element's center averaged → moderate score.")
    print(f"  New CoM: area-weighted center of mass is far from canvas center.\n")

    actions = [
        {"action": "add_element", "element_type": "shape",
         "x": 0, "y": 0, "width": 300, "height": 200,
         "color": "#2B2B2B", "shape_type": "rectangle"},
        {"action": "add_element", "element_type": "text",
         "content": "CORNER", "x": 20, "y": 30, "width": 260, "height": 60,
         "font_size": 40, "text_color": "#FFFFFF",
         "font_family": "display", "font_weight": "bold"},
        {"action": "add_element", "element_type": "shape",
         "shape_type": "button", "x": 20, "y": 120,
         "width": 160, "height": 50, "color": "#FF4444",
         "label": "CLICK", "label_color": "#FFFFFF"},
        {"action": "submit"},
    ]

    for i, action in enumerate(actions):
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            bd = info.get("reward_breakdown", {})
            layout = bd.get("details", {}).get("layout", {})
            print(f"  Balance (CoM): {layout.get('balance', '?')}")
            print(f"  (1.0 = centered, 0.0 = extreme corner)")
            print(f"  Layout score: {bd.get('layout', '?')}")
            print(f"  Final score: {info.get('potential', '?')}")
    save_png(env.canvas, "demo_15_com.png")
    print(f"\n  Saved: demo_15_com.png")




# ── Summary & main ────────────────────────────────────────────────────────────


def main() -> None:
    demos = [
        ("demo_1_good.png", demo_good_design),
        ("demo_2_template.png", demo_template_edit),
        ("demo_3_clipping.png", demo_text_clipping),
        ("demo_4_contrast.png", demo_poor_contrast),
        ("demo_5_overlap.png", demo_overlap),
        ("demo_6_monotone.png", demo_monotone),
        ("demo_7_missing.png", demo_missing_constraints),
        ("demo_8_grid.png", demo_grid_aligned),
        ("demo_9_minimal.png", demo_minimal),
        ("demo_10_rich.png", demo_rich),
        ("demo_11_empty.png", demo_empty),
        ("demo_12_lowlevel.png", demo_low_level),
        ("demo_13_delta.png", demo_delta_shaping),
        ("demo_14_rainbow.png", demo_rainbow),
        ("demo_15_com.png", demo_center_of_mass),
    ]
    for _, fn in demos:
        fn()

    _print_header(f"All {len(demos)} demos complete")
    print("  Output files:")
    for path, _ in demos:
        print(f"    {path}")


if __name__ == "__main__":
    main()
