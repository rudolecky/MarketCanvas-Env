# WRITEUP

## State and Action Spaces

**Observation.** The agent receives a semantic JSON state — a structured document listing every element's properties (position, dimensions, colours, typography, styling, group membership), pre-computed spatial relationships (overlapping pairs, in-bounds flags), and the group hierarchy. This mirrors a DOM/accessibility tree and lets LLM agents reason about layout without performing geometry in-context. An optional RGB pixel array (800×600×3) is available for VLM training.

**Action spaces.** The environment implements both action spaces from the assignment. The *high-level semantic* space has 15 actions (add/remove/move/resize elements, change colours and text, set opacity/rotation/border/shadow, group/ungroup, submit) via JSON dicts — natural for LLM tool calling. The *low-level computer-use* space has 4 actions (mouse_move, mouse_click, mouse_drag, keyboard_type) operating on a visual UI with a toolbar (Select/Text/Shape/Image buttons, colour palette, Submit). A state machine maps pixel interactions to semantic operations; each low-level action reports which high-level action it triggered. Both modes share the same canvas engine, reward function, and episode lifecycle, enabling a training curriculum: Phase 1 trains design intent via high-level actions, Phase 2 trains UI operation via low-level actions, Phase 3 transfers to real software. A hierarchical options framework — where a high-level policy emits goals and a goal-conditioned low-level policy executes mouse/keyboard sequences — is the natural extension; the `semantic_action` reporting already provides the goal-completion signal.

**Templates.** The environment supports starting from pre-populated canvases (sale_banner, social_post, presentation_slide, youtube_thumbnail), reflecting that most real design tool usage is editing, not creation from scratch.

## Reward Function

The reward combines six sub-scorers through a pipeline: weighted sum → critical failure multiplier → normalised sigmoid → clamped mapping to [-1, 1]. Weights: 25% constraint, 15% layout, 15% contrast, 5% grid, 10% colorfulness, 30% complexity. Scorers with weight 0 are skipped.

**Potential-based reward shaping.** Rather than sparse terminal-only reward, the quality score acts as a potential function Φ(s). At every step the agent receives Φ(s') - Φ(s) - step_penalty (0.01 per action). This is potential-based shaping (Ng et al., 1999) — it preserves the optimal policy while providing dense signal. The step penalty discourages action spamming.

**Constraint satisfaction** parses the prompt for required elements via keyword matching. 
**Layout quality** averages seven sub-scores (in-bounds, center-of-mass balance, text clipping, visual hierarchy, whitespace margins, alignment edges) then multiplied by the overlap ratio. Center of mass uses area-weighted CoM distance from canvas center — this allows intentional asymmetric layouts while penalising lopsided designs. Hierarchy checks font sizes decrease by y-position. Margins penalise content < 10px from edges. Alignment edges reward shared left/right/center x-coordinates. Overlap is multiplicative. 
**WCAG contrast** walks the z-stack, sampling actual rendered pixels when text overlays real images, and scores quadratically: (ratio/threshold)². 
**Grid/spacing** rewards alignment to a 20px grid. 
**Colorfulness** uses the Hasler & Süsstrunk CFN metric with a palette constraint (> 6 distinct colours penalised) to prevent rainbow chaos. 
**Design complexity** scores element count (minimum area filter of 400px² to prevent tiny-element inflation), union area coverage (scanline algorithm, prevents double-counting from stacked rectangles), and type diversity.

After the weighted sum, a *critical failure multiplier* penalises structural scores below 0.4. A *normalised sigmoid* (steepness=10, midpoint=0.5) then maps the result — unlike a power curve, sigmoid preserves gradient signal at both extremes rather than crushing low scores to flat zero. The output is clamped to [-1, 1] against floating-point drift.

**Reward hacking mitigations built in:** union area prevents overlap-based coverage inflation, minimum area filter blocks tiny-element count inflation, palette constraint prevents rainbow CFN exploitation, step penalty discourages spamming, center of mass prevents naive centering exploits. 

**Remaining vulnerabilities:** 
- constraint gaming with minimal content (LLM-as-judge would fix)
- template submit-immediately (edit-distance check would fix).

## MCP API Tooling

The environment is wrapped in a 19-tool MCP server. Rather than a single generic `execute_action(json_string)`, we expose individual typed tools — `add_text(content, x, y, font_size, ...)`, `move_element(element_id, x, y)`, etc. — which give LLMs direct access to parameter names and types in the tool schema. Tools are grouped into: session management (reset_canvas, list_templates), observation (get_canvas_state for semantic JSON, get_canvas_image for base64 PNG screenshots, get_current_reward for score preview), high-level semantic (10 tools), and low-level computer use (4 tools). In low-level mode, get_canvas_image returns the full 800×648 composite with toolbar and cursor — the visual observation a VLM agent needs. The MCP server is the deployment interface; for training, `env.step()` is called directly in-process to avoid HTTP/SSE latency.

## Scaling to 10,000 Parallel Rollouts

**Bottlenecks:** (1) PIL rendering is single-threaded — 100K renders/iteration would take minutes. (2) VLM inference dominates: 10K images per step at ~100ms/image. (3) Semantic JSON serialisation: 20–50MB/step across 10K envs. (4) MCP transport adds per-call latency unsuitable for training.

**Redesign:** Vectorise environments via Gymnasium's `AsyncVectorEnv` (immediate) or JAX `vmap` over fixed-size NumPy state arrays (higher payoff). Decouple rendering from stepping — most reward scorers need only semantic state; only colorfulness and VLM observations require pixels. Replace PIL with GPU batch rendering (nvdiffrast or a custom Triton kernel: ~100 LOC for 10K canvas composites in <100ms). Bypass MCP for training, calling `env.step()` in-process. Send downscaled 224×224 images plus compressed semantic summaries to the VLM.