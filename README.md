# MarketCanvas-Env

A minimalist, deterministically simulated 2D design canvas ("Mini-Canva") that exposes a standard RL interface (State, Action, Reward) and simultaneously acts as a Model Context Protocol (MCP) server. Designed to emulate key workflows from Canva, Figma, and Google Workspace.

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Run the demo (3 modes: from scratch, preset, template editing)
python demo.py

# Run tests
pytest tests/ -v

# Start the MCP server (for LLM tool-calling integration)
python -m mcp_server.server
```

## Architecture

```
marketcanvas/
  constants.py  — All tunable parameters in one place
  elements.py   — Element types (Text, Shape, Image, Group)
  canvas.py     — Core data model with CRUD + grouping
  templates.py  — Pre-populated starter canvases (sale_banner, social_post, etc.)
  state.py      — Observation builders (semantic JSON + visual RGB)
  actions.py    — 15 semantic actions + validation/dispatch
  reward.py     — 5-component heuristic reward (constraints, layout, WCAG, grid, CFN)
  render.py     — PIL-based renderer with opacity, rotation, shadows, borders
  env.py        — Gymnasium-compatible environment wrapper

mcp_server/
  server.py     — MCP server: 5 tools for LLM agent interaction
```

## Features

| Feature | Description |
|---------|-------------|
| **Element types** | Text, Shape (rectangle/button), Image placeholder, Group/Frame |
| **Visual properties** | opacity, rotation, border_radius, border, drop shadow |
| **Text realism** | font_family (sans/serif/mono/display), font_weight, text_align |
| **Templates** | Pre-populated starting canvases for common design tasks |
| **Grouping** | Create/dissolve groups, move groups with children |
| **Reward function** | Constraint satisfaction + layout quality + WCAG contrast + grid/spacing + colorfulness (CFN) |

## Action Space (15 actions)

**Core:** add_element, remove_element, move_element, resize_element, change_color, change_text
**Styling:** set_opacity, set_rotation, set_border, set_border_radius, set_shadow
**Grouping:** group_elements, ungroup, move_group
**Control:** submit

## MCP Tools (19 tools)

**Session:** `reset_canvas`, `list_available_templates`

**Observation:** `get_canvas_state` (semantic JSON), `get_canvas_image` (base64 PNG screenshot), `get_current_reward` (6-component score preview)

**High-level semantic:**  `add_text`, `add_shape`, `add_image`, `move_element`, `resize_element`, `change_color`, `change_text`, `remove_element`, `group_elements`, `submit_design`

**Low-level computer use:** `mouse_move`, `mouse_click`, `mouse_drag`, `keyboard_type`

See [WRITEUP.md](WRITEUP.md) for design rationale and scaling discussion.
