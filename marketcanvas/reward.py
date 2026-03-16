"""Heuristic reward function for MarketCanvas-Env.

The reward is a weighted combination of six sub-scores, each in [0, 1]:
  1. Constraint satisfaction — are the required elements present?
  2. Layout / aesthetics    — alignment, overlap, bounds, text clipping.
  3. Accessibility          — WCAG contrast ratios for text.
  4. Grid / snap            — alignment to grid and consistent spacing.
  5. Colorfulness (CFN)     — Hasler & Süsstrunk perceptual colorfulness.
  6. Design complexity      — element count, canvas coverage, type diversity.

The final scalar reward is mapped to [-1.0, 1.0].
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .canvas import Canvas
from .constants import (
    ALIGNMENT_TOLERANCE,
    BACKGROUND_LAYER_AREA_THRESHOLD,
    CFN_HIGH,
    CFN_LOW,
    CFN_TAPER,
    COLOR_MATCH_DISTANCE_THRESHOLD,
    COLOR_NAME_EXEMPLARS,
    COVERAGE_HIGH,
    COVERAGE_LOW,
    CRITICAL_PENALTY_EXPONENT,
    CRITICAL_FAILURE_THRESHOLD,
    ELEMENT_COUNT_CLUTTER,
    ELEMENT_COUNT_IDEAL,
    ELEMENT_COUNT_MAX,
    ELEMENT_TYPE_COUNT,
    GRID_CELL_SIZE,
    GRID_SNAP_TOLERANCE,
    HEADLINE_MIN_FONT_SIZE,
    HIERARCHY_TOP_ZONE_FRACTION,
    MARGIN_IDEAL,
    MARGIN_MIN,
    MAX_PALETTE_COLORS,
    MIN_ELEMENT_AREA,
    NEUTRAL_SCORE,
    REWARD_WEIGHTS,
    SIGMOID_MIDPOINT,
    SIGMOID_STEEPNESS,
    SPACING_TOLERANCE,
    STEP_PENALTY,
    WCAG_CONTRAST_LARGE,
    WCAG_CONTRAST_NORMAL,
    WCAG_LARGE_TEXT_FONT_SIZE,
)
from .elements import (
    CanvasElement,
    GroupElement,
    ImageElement,
    ShapeElement,
    TextElement,
)


# ── Public API ────────────────────────────────────────────────────────────────


@dataclass
class RewardBreakdown:
    """Detailed reward breakdown for debugging / logging."""

    constraint_score: float  # [0, 1]
    layout_score: float  # [0, 1]
    contrast_score: float  # [0, 1]
    grid_score: float  # [0, 1]
    colorfulness_score: float  # [0, 1]
    complexity_score: float  # [0, 1]
    total: float  # [-1, 1]
    details: dict  # per-sub-score explanations


def _sigmoid_map(x: float) -> float:
    """Map raw [0,1] score through a normalised sigmoid curve.

    Unlike a power curve, sigmoid preserves gradient signal at both
    ends — low scores still get meaningful gradient, and high scores
    don't saturate as aggressively.
    """
    k = SIGMOID_STEEPNESS
    m = SIGMOID_MIDPOINT
    # Raw sigmoid
    s = lambda v: 1.0 / (1.0 + math.exp(-k * (v - m)))
    # Normalise so s(0)→0 and s(1)→1
    s0, s1 = s(0), s(1)
    return (s(x) - s0) / (s1 - s0)


def compute_reward(
    canvas: Canvas,
    target_prompt: str,
    weights: tuple[float, float, float, float, float, float] = REWARD_WEIGHTS,
) -> RewardBreakdown:
    """Compute the episode reward for a canvas given a target prompt.

    Parameters
    ----------
    canvas : Canvas
    target_prompt : str
        Natural-language description of the desired design.
    weights : tuple
        (constraint, layout, contrast, grid, colorfulness, complexity).
        Must sum to 1.  Sub-scorers with weight 0 are skipped entirely.

    Returns
    -------
    RewardBreakdown with individual scores and the combined total in [-1, 1].
    """
    details: dict = {}
    w_c, w_l, w_ct, w_g, w_cf, w_cx = weights

    # Render once for all scorers that need pixel data (contrast, colorfulness).
    rendered = None
    if w_ct > 0 or w_cf > 0:
        has_real_images = any(
            isinstance(e, ImageElement) and e.src for e in canvas.elements
        )
        if has_real_images or w_cf > 0:
            from .render import render_to_image
            rendered = render_to_image(canvas)

    cs = _constraint_score(canvas, target_prompt, details) if w_c > 0 else 0.0
    ls = _layout_score(canvas, details) if w_l > 0 else 0.0
    ct = _contrast_score(canvas, details, rendered) if w_ct > 0 else 0.0
    gs = _grid_score(canvas, details) if w_g > 0 else 0.0
    cf = _colorfulness_score(canvas, details, rendered) if w_cf > 0 else 0.0
    cx = _complexity_score(canvas, details) if w_cx > 0 else 0.0

    raw = w_c * cs + w_l * ls + w_ct * ct + w_g * gs + w_cf * cf + w_cx * cx

    # Critical failure multiplier: structural failures drag total toward -1.
    critical_scores = [s for s, w in zip(
        [cs, ls, ct], [w_c, w_l, w_ct]
    ) if w > 0]
    if critical_scores:
        critical_min = min(critical_scores)
        if critical_min < CRITICAL_FAILURE_THRESHOLD:
            penalty = (critical_min / CRITICAL_FAILURE_THRESHOLD) ** CRITICAL_PENALTY_EXPONENT
            raw *= penalty

    # Sigmoid curve: preserves gradient signal at both ends.
    raw = _sigmoid_map(raw)

    total = 2.0 * raw - 1.0  # map to [-1, 1]
    total = max(-1.0, min(1.0, total))  # clamp against FP drift

    return RewardBreakdown(
        constraint_score=round(cs, 4),
        layout_score=round(ls, 4),
        contrast_score=round(ct, 4),
        grid_score=round(gs, 4),
        colorfulness_score=round(cf, 4),
        complexity_score=round(cx, 4),
        total=round(total, 4),
        details=details,
    )


# ── 1. Constraint satisfaction ────────────────────────────────────────────────

# Simple keyword-based prompt parsing.  Production would use an LLM to extract
# structured constraints; here we keep it deterministic.


def _constraint_score(canvas: Canvas, prompt: str, details: dict) -> float:
    """Check whether required elements mentioned in the prompt are present."""
    prompt_lower = prompt.lower()
    checks: list[tuple[str, bool]] = []

    # -- Headline / title --
    if any(kw in prompt_lower for kw in ("headline", "title", "heading")):
        has_headline = any(
            isinstance(e, TextElement) and e.font_size >= HEADLINE_MIN_FONT_SIZE
            for e in canvas.elements
        )
        checks.append(("headline_present", has_headline))

    # -- CTA / button --
    if any(kw in prompt_lower for kw in ("cta", "button", "call to action")):
        has_button = any(
            isinstance(e, ShapeElement) and e.shape_type == "button"
            for e in canvas.elements
        )
        checks.append(("cta_button_present", has_button))

    # -- Specific color in CTA (e.g. "yellow CTA button") --
    color_match = re.search(
        r"(red|blue|green|yellow|orange|purple|black|white)\s+"
        r"(?:cta|button|call.to.action)",
        prompt_lower,
    )
    if color_match:
        target_color_name = color_match.group(1)
        has_colored_button = any(
            isinstance(e, ShapeElement)
            and e.shape_type == "button"
            and _color_matches_name(e.color, target_color_name)
            for e in canvas.elements
        )
        checks.append((f"button_color_{target_color_name}", has_colored_button))

    # -- Image --
    if any(kw in prompt_lower for kw in ("image", "photo", "picture", "graphic")):
        has_image = any(isinstance(e, ImageElement) for e in canvas.elements)
        checks.append(("image_present", has_image))

    # -- "good contrast" is handled by the contrast sub-scorer, but we note it --
    if "contrast" in prompt_lower:
        checks.append(("contrast_requested", True))  # always passes; real check below

    if not checks:
        details["constraints"] = "No constraints parsed from prompt"
        return NEUTRAL_SCORE

    passed = sum(1 for _, ok in checks if ok)
    details["constraints"] = {name: ok for name, ok in checks}
    return passed / len(checks)


# ── 2. Layout / aesthetics ────────────────────────────────────────────────────


def _layout_score(canvas: Canvas, details: dict) -> float:
    """Score layout quality: bounds, overlap, alignment, and text clipping."""
    from .render import measure_text

    elements = _content_elements(canvas)
    all_elements = canvas.elements
    if not all_elements:
        details["layout"] = "No elements"
        return 0.0

    n = len(all_elements)
    sub_scores: list[float] = []

    # a) In-bounds ratio (all elements)
    in_bounds = sum(
        1
        for e in all_elements
        if e.x >= 0
        and e.y >= 0
        and (e.x + e.width) <= canvas.width
        and (e.y + e.height) <= canvas.height
    )
    bounds_ratio = in_bounds / n
    sub_scores.append(bounds_ratio)

    # b) Overlap penalty — only between content elements
    nc = len(elements)
    if nc >= 2:
        pairs = 0
        clean = 0
        for i, a in enumerate(elements):
            for b in elements[i + 1 :]:
                pairs += 1
                if not a.overlaps(b):
                    clean += 1
        overlap_ratio = clean / pairs if pairs else 1.0
    else:
        overlap_ratio = 1.0
    # Note: overlap_ratio is applied multiplicatively below, not added here.

    # c) Center of mass balance (content elements only)
    #    Instead of rewarding centering everything on the midline, compute
    #    the area-weighted center of mass and reward it being near canvas center.
    #    This allows intentional asymmetric layouts while penalising
    #    lopsided designs.
    elems_for_balance = elements if elements else all_elements
    canvas_cx = canvas.width / 2
    canvas_cy = canvas.height / 2
    total_area = sum(e.width * e.height for e in elems_for_balance)
    if total_area > 0:
        com_x = sum(e.center()[0] * e.width * e.height for e in elems_for_balance) / total_area
        com_y = sum(e.center()[1] * e.width * e.height for e in elems_for_balance) / total_area
        max_dist = math.sqrt(canvas_cx**2 + canvas_cy**2)
        com_dist = math.sqrt((com_x - canvas_cx)**2 + (com_y - canvas_cy)**2)
        balance = 1.0 - min(com_dist / max_dist, 1.0)
    else:
        balance = 0.5
    sub_scores.append(balance)

    # d) Text clipping — penalize text whose rendered pixels overflow
    #    the element bounding box or extend beyond the canvas.
    text_elems = [e for e in all_elements if isinstance(e, TextElement)]
    if text_elems:
        clip_scores = []
        clip_details = []
        for te in text_elems:
            tw, th = measure_text(te)
            if tw == 0 or th == 0:
                clip_scores.append(1.0)
                continue
            # Continuous clip: how much of the rendered text fits?
            # 1.0 if fully contained, degrades proportionally to overflow.
            fit_w = min(1.0, te.width / tw)
            fit_h = min(1.0, te.height / th)
            fit_canvas_w = min(1.0, (canvas.width - te.x) / tw) if tw > 0 else 1.0
            fit_canvas_h = min(1.0, (canvas.height - te.y) / th) if th > 0 else 1.0
            elem_clip = min(fit_w, fit_h, fit_canvas_w, fit_canvas_h)
            elem_clip = max(0.0, elem_clip)
            clip_scores.append(elem_clip)
            if elem_clip < 1.0:
                clip_details.append({
                    "id": te.id,
                    "rendered": [tw, th],
                    "element_box": [te.width, te.height],
                    "fit_score": round(elem_clip, 3),
                    "overflow_bbox": fit_w < 1.0 or fit_h < 1.0,
                    "overflow_canvas": fit_canvas_w < 1.0 or fit_canvas_h < 1.0,
                })
        text_clip_ratio = sum(clip_scores) / len(clip_scores)
    else:
        text_clip_ratio = 1.0
        clip_details = []
    sub_scores.append(text_clip_ratio)

    # e) Visual hierarchy — do text elements follow a clear size ordering?
    #    Largest text should be near the top; sizes should generally
    #    decrease or stay equal as y increases.
    hierarchy_score = _visual_hierarchy(text_elems, canvas)
    sub_scores.append(hierarchy_score)

    # f) Whitespace / margins — content should have breathing room
    #    from canvas edges, not pressed against the border.
    margin_score = _margin_score(elements, canvas)
    sub_scores.append(margin_score)

    # g) Alignment edges — professional layouts have elements that
    #    share left, right, or center x-coordinates.
    alignment_score = _alignment_edge_score(elements)
    sub_scores.append(alignment_score)

    # Overlap is a multiplicative penalty: complete overlap makes the
    # layout unusable regardless of other properties.
    score = sum(sub_scores) / len(sub_scores)
    score *= overlap_ratio

    details["layout"] = {
        "in_bounds_ratio": round(bounds_ratio, 3),
        "non_overlap_ratio": round(overlap_ratio, 3),
        "balance": round(balance, 3),
        "text_clip_ratio": round(text_clip_ratio, 3),
        "hierarchy": round(hierarchy_score, 3),
        "margins": round(margin_score, 3),
        "alignment_edges": round(alignment_score, 3),
        "clipped_texts": clip_details,
    }
    return score


# ── 3. Accessibility / contrast ───────────────────────────────────────────────


def _contrast_score(canvas: Canvas, details: dict, rendered=None) -> float:
    """Check WCAG AA contrast for all text elements.

    For each text element we walk the z-stack downward to find the
    topmost opaque element whose bounding box contains the text's center.
    When an ImageElement with a real ``src`` is behind the text, the
    actual rendered pixel colour is sampled (requires one render pass).
    """
    text_elems = [e for e in canvas.elements if isinstance(e, TextElement)]
    if not text_elems:
        details["contrast"] = "No text elements"
        return NEUTRAL_SCORE

    non_text = sorted(
        (e for e in canvas.elements if not isinstance(e, (TextElement, GroupElement))),
        key=lambda e: e.z_index,
        reverse=True,
    )

    # Pre-render if needed and not already provided
    if rendered is None:
        has_real_images = any(
            isinstance(e, ImageElement) and e.src for e in non_text
        )
        if has_real_images:
            from .render import render_to_image
            rendered = render_to_image(canvas)

    results = []
    for te in text_elems:
        bg_color = _find_visual_background(te, non_text, canvas, rendered)
        ratio = _contrast_ratio(te.text_color, bg_color)
        threshold = (
            WCAG_CONTRAST_LARGE
            if te.font_size >= WCAG_LARGE_TEXT_FONT_SIZE
            else WCAG_CONTRAST_NORMAL
        )
        # Quadratic score: (ratio/threshold)² — this heavily penalises
        # near-invisible text while giving reasonable partial credit
        # for slightly-below-threshold ratios.
        # ratio=1.0 / threshold=4.5 → 0.05 (nearly zero)
        # ratio=3.0 / threshold=4.5 → 0.44 (moderate credit)
        # ratio=4.5 / threshold=4.5 → 1.0 (full credit)
        elem_score = min(1.0, (ratio / threshold) ** 2)
        results.append(
            {
                "id": te.id,
                "ratio": round(ratio, 2),
                "threshold": threshold,
                "score": round(elem_score, 4),
                "pass": ratio >= threshold,
                "bg_color_used": bg_color,
            }
        )

    score = sum(r["score"] for r in results) / len(results)
    details["contrast"] = results
    return score


# ── 4. Grid / snap scoring ────────────────────────────────────────────────────


def _grid_score(canvas: Canvas, details: dict) -> float:
    """Score how well elements align to a virtual grid and maintain
    consistent spacing.

    Sub-components:
      a) Grid snap — fraction of elements whose (x, y) are near a grid line.
      b) Consistent spacing — for horizontally or vertically arranged
         elements, how uniform the gaps are.
    """
    elements = _content_elements(canvas)
    if len(elements) < 2:
        details["grid"] = "Too few content elements to score"
        return NEUTRAL_SCORE

    # a) Grid snap: what fraction of elements have x or y near a grid line?
    snapped = 0
    for e in elements:
        x_snap = (e.x % GRID_CELL_SIZE) <= GRID_SNAP_TOLERANCE or (
            GRID_CELL_SIZE - e.x % GRID_CELL_SIZE
        ) <= GRID_SNAP_TOLERANCE
        y_snap = (e.y % GRID_CELL_SIZE) <= GRID_SNAP_TOLERANCE or (
            GRID_CELL_SIZE - e.y % GRID_CELL_SIZE
        ) <= GRID_SNAP_TOLERANCE
        if x_snap and y_snap:
            snapped += 1
    snap_ratio = snapped / len(elements)

    # b) Consistent spacing: sort elements by y, compute vertical gaps,
    #    then measure how uniform they are.
    sorted_by_y = sorted(elements, key=lambda e: e.y)
    gaps = []
    for i in range(len(sorted_by_y) - 1):
        a = sorted_by_y[i]
        b = sorted_by_y[i + 1]
        gap = b.y - (a.y + a.height)
        gaps.append(gap)

    if gaps:
        mean_gap = sum(gaps) / len(gaps)
        deviations = [abs(g - mean_gap) for g in gaps]
        avg_dev = sum(deviations) / len(deviations)
        spacing_score = max(0.0, 1.0 - avg_dev / SPACING_TOLERANCE)
    else:
        spacing_score = 1.0

    score = 0.5 * snap_ratio + 0.5 * spacing_score
    details["grid"] = {
        "snap_ratio": round(snap_ratio, 3),
        "spacing_consistency": round(spacing_score, 3),
    }
    return score


# ── 5. Colorfulness (Hasler & Süsstrunk, 2003) ────────────────────────────────


def _colorfulness_score(canvas: Canvas, details: dict, rendered=None) -> float:
    """Score perceptual colorfulness using the Hasler & Süsstrunk metric.

    The CFN metric operates on the rendered pixel array.  A palette size
    constraint penalises designs with too many distinct colours (> MAX_PALETTE_COLORS),
    preventing chaotic rainbow layouts from exploiting high CFN.
    """
    from .render import render_to_image

    if rendered is None:
        rendered = render_to_image(canvas)
    arr = np.array(rendered).astype(np.float64)

    if arr.ndim < 3 or arr.shape[2] < 3:
        details["colorfulness"] = {"cfn": 0.0, "score": 0.0, "note": "Invalid image"}
        return 0.0

    R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    rg = R - G
    yb = 0.5 * (R + G) - B

    std_rg = float(np.std(rg))
    std_yb = float(np.std(yb))
    mean_rg = float(np.mean(rg))
    mean_yb = float(np.mean(yb))

    cfn = math.sqrt(std_rg**2 + std_yb**2) + 0.3 * math.sqrt(mean_rg**2 + mean_yb**2)

    # Map CFN to [0, 1] with a target range and linear taper
    if CFN_LOW <= cfn <= CFN_HIGH:
        cfn_score = 1.0
    elif cfn < CFN_LOW:
        cfn_score = max(0.0, 1.0 - (CFN_LOW - cfn) / CFN_TAPER)
    else:
        cfn_score = max(0.0, 1.0 - (cfn - CFN_HIGH) / CFN_TAPER)

    # Palette constraint: count distinct colours from element declarations
    # (not pixel-level, which would be noisy from anti-aliasing/images).
    palette = set()
    for e in canvas.elements:
        if isinstance(e, GroupElement):
            continue
        palette.add(e.color.upper() if e.color else "")
        if isinstance(e, TextElement):
            palette.add(e.text_color.upper() if e.text_color else "")
    palette.discard("")
    n_colors = len(palette)

    if n_colors <= MAX_PALETTE_COLORS:
        palette_score = 1.0
    else:
        # Gentle taper: each excess colour reduces score by 0.1
        palette_score = max(0.0, 1.0 - 0.1 * (n_colors - MAX_PALETTE_COLORS))

    score = cfn_score * palette_score

    details["colorfulness"] = {
        "cfn": round(cfn, 2),
        "target_range": [CFN_LOW, CFN_HIGH],
        "palette_colors": n_colors,
        "max_palette": MAX_PALETTE_COLORS,
        "palette_score": round(palette_score, 3),
        "score": round(score, 4),
    }
    return score


# ── 6. Design complexity ──────────────────────────────────────────────────────


def _complexity_score(canvas: Canvas, details: dict) -> float:
    """Score design complexity: element count, canvas coverage, type diversity.

    Uses union area (not sum) for coverage to prevent double-counting
    overlapping elements.  Filters out tiny elements (< MIN_ELEMENT_AREA)
    from the count to prevent inflating it with invisible dots.
    """
    elements = _content_elements(canvas)

    # Filter out tiny elements from counting
    significant = [e for e in elements if e.width * e.height >= MIN_ELEMENT_AREA]
    n = len(significant)

    if n == 0:
        details["complexity"] = {
            "element_count_score": 0.0,
            "coverage_score": 0.0,
            "type_diversity_score": 0.0,
            "content_elements": 0,
            "filtered_tiny": len(elements) - n,
        }
        return 0.0

    # a) Element count — 0 for 0-1 elements, ramp from 2 to IDEAL
    if n <= 1:
        count_score = 0.0
    elif n < ELEMENT_COUNT_IDEAL:
        count_score = (n - 1) / (ELEMENT_COUNT_IDEAL - 1)
    elif n <= ELEMENT_COUNT_MAX:
        count_score = 1.0
    elif n < ELEMENT_COUNT_CLUTTER:
        count_score = 1.0 - (n - ELEMENT_COUNT_MAX) / (
            ELEMENT_COUNT_CLUTTER - ELEMENT_COUNT_MAX
        )
    else:
        count_score = 0.0

    # b) Canvas coverage — UNION area to prevent double-counting overlaps
    canvas_area = canvas.width * canvas.height
    union_area = _union_area(significant)
    coverage = min(union_area / canvas_area, 1.0) if canvas_area > 0 else 0.0

    if COVERAGE_LOW <= coverage <= COVERAGE_HIGH:
        coverage_score = 1.0
    elif coverage < COVERAGE_LOW:
        ratio = coverage / COVERAGE_LOW if COVERAGE_LOW > 0 else 0.0
        coverage_score = ratio ** 2
    else:
        coverage_score = max(0.0, 1.0 - (coverage - COVERAGE_HIGH) / (1.0 - COVERAGE_HIGH))

    # c) Type diversity
    types_present = set(e.element_type for e in significant)
    type_diversity = len(types_present) / ELEMENT_TYPE_COUNT

    score = (count_score + coverage_score + type_diversity) / 3.0
    details["complexity"] = {
        "element_count_score": round(count_score, 3),
        "coverage_score": round(coverage_score, 3),
        "coverage_fraction": round(coverage, 3),
        "type_diversity_score": round(type_diversity, 3),
        "types_present": sorted(types_present),
        "content_elements": n,
        "filtered_tiny": len(elements) - n,
    }
    return score


def _union_area(elements: list) -> float:
    """Compute the union area of axis-aligned bounding boxes.

    Uses a simple scanline approach: collect all x-edges, then for each
    vertical strip compute the merged y-intervals.  This is O(n² log n)
    but n is typically < 20 so performance is fine.
    """
    if not elements:
        return 0.0

    # Collect x-edges
    x_edges = set()
    for e in elements:
        x_edges.add(e.x)
        x_edges.add(e.x + e.width)
    x_sorted = sorted(x_edges)

    total = 0.0
    for i in range(len(x_sorted) - 1):
        x_lo, x_hi = x_sorted[i], x_sorted[i + 1]
        strip_width = x_hi - x_lo
        if strip_width <= 0:
            continue

        # Collect y-intervals that overlap this x-strip
        intervals = []
        for e in elements:
            if e.x < x_hi and e.x + e.width > x_lo:
                intervals.append((e.y, e.y + e.height))

        # Merge overlapping y-intervals
        intervals.sort()
        merged_height = 0.0
        cur_lo, cur_hi = -1e9, -1e9
        for lo, hi in intervals:
            if lo > cur_hi:
                merged_height += max(0.0, cur_hi - cur_lo)
                cur_lo, cur_hi = lo, hi
            else:
                cur_hi = max(cur_hi, hi)
        merged_height += max(0.0, cur_hi - cur_lo)

        total += strip_width * merged_height
    return total


# ── Layout refinement helpers ─────────────────────────────────────────────────


def _visual_hierarchy(text_elems: list, canvas: Canvas) -> float:
    """Score whether text elements follow a clear visual hierarchy.

    Checks two things:
      1. The largest text (by font_size) is in the top zone of the canvas.
      2. Font sizes generally decrease or stay equal as y increases
         (headline at top, body at bottom).
    """
    if len(text_elems) < 2:
        return 1.0  # nothing to violate

    # Sort by y position
    sorted_by_y = sorted(text_elems, key=lambda e: e.y)

    # Sub-score 1: largest text is in the top zone
    largest = max(text_elems, key=lambda e: e.font_size)
    top_zone = canvas.height * HIERARCHY_TOP_ZONE_FRACTION
    prominence = 1.0 if largest.y < top_zone else max(0.0, 1.0 - (largest.y - top_zone) / canvas.height)

    # Sub-score 2: monotonically non-increasing font sizes by y
    # Count what fraction of adjacent pairs are correctly ordered.
    correct = 0
    for i in range(len(sorted_by_y) - 1):
        if sorted_by_y[i].font_size >= sorted_by_y[i + 1].font_size:
            correct += 1
    ordering = correct / (len(sorted_by_y) - 1)

    return (prominence + ordering) / 2


def _margin_score(content_elements: list, canvas: Canvas) -> float:
    """Score whitespace / margin quality.

    Measures the minimum distance from any content element to each
    canvas edge.  Rewards designs where content has breathing room
    (>= MARGIN_IDEAL px from edges) and penalises those pressed
    against the border (< MARGIN_MIN px).
    """
    if not content_elements:
        return 1.0

    min_left = min(e.x for e in content_elements)
    min_top = min(e.y for e in content_elements)
    min_right = min(canvas.width - (e.x + e.width) for e in content_elements)
    min_bottom = min(canvas.height - (e.y + e.height) for e in content_elements)

    margins = [min_left, min_top, min_right, min_bottom]
    scores = []
    for m in margins:
        if m >= MARGIN_IDEAL:
            scores.append(1.0)
        elif m >= MARGIN_MIN:
            scores.append((m - MARGIN_MIN) / (MARGIN_IDEAL - MARGIN_MIN))
        else:
            scores.append(0.0)

    return sum(scores) / len(scores)


def _alignment_edge_score(content_elements: list) -> float:
    """Score how well elements share alignment edges.

    For each element, extract left (x), right (x+w), and center_x.
    Count how many elements share at least one alignment coordinate
    with another element (within ALIGNMENT_TOLERANCE).  The score is
    the fraction of elements that are aligned with at least one peer.
    """
    if len(content_elements) < 2:
        return 1.0

    # Collect all edge coordinates per element
    edges = []
    for e in content_elements:
        edges.append((e.x, e.x + e.width, e.x + e.width / 2))

    aligned_count = 0
    for i, (l1, r1, c1) in enumerate(edges):
        has_peer = False
        for j, (l2, r2, c2) in enumerate(edges):
            if i == j:
                continue
            if (abs(l1 - l2) <= ALIGNMENT_TOLERANCE
                    or abs(r1 - r2) <= ALIGNMENT_TOLERANCE
                    or abs(c1 - c2) <= ALIGNMENT_TOLERANCE
                    or abs(l1 - c2) <= ALIGNMENT_TOLERANCE
                    or abs(c1 - l2) <= ALIGNMENT_TOLERANCE):
                has_peer = True
                break
        if has_peer:
            aligned_count += 1

    return aligned_count / len(content_elements)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _content_elements(canvas: Canvas) -> list[CanvasElement]:
    """Return non-background, non-group elements."""
    return [
        e
        for e in canvas.elements
        if not isinstance(e, GroupElement)
        and not _is_background_layer(e, canvas)
    ]


def _is_background_layer(elem: CanvasElement, canvas: Canvas) -> bool:
    """Heuristic: an element is a background layer if it is a plain rectangle
    (no label) covering ≥ threshold of the canvas area."""
    if not isinstance(elem, ShapeElement):
        return False
    if elem.shape_type != "rectangle":
        return False
    if elem.label:
        return False
    elem_area = elem.width * elem.height
    canvas_area = canvas.width * canvas.height
    return elem_area >= BACKGROUND_LAYER_AREA_THRESHOLD * canvas_area


def _find_visual_background(
    text_elem: TextElement,
    non_text_z_desc: list[CanvasElement],
    canvas: Canvas,
    rendered=None,
) -> str:
    """Walk the z-stack downward from just below *text_elem* to find the
    topmost opaque element whose bounding box contains the text's center.

    For ImageElement with a loaded ``src``, the actual rendered pixel
    colour is sampled rather than using the placeholder fill, since a
    real photograph has spatially varying brightness.

    If *rendered* is provided it is reused to avoid re-rendering.
    """
    tcx, tcy = text_elem.center()
    for elem in non_text_z_desc:
        if elem.z_index >= text_elem.z_index:
            continue
        if (
            elem.x <= tcx <= elem.x + elem.width
            and elem.y <= tcy <= elem.y + elem.height
        ):
            # For image elements with a real src, sample the rendered pixel
            if isinstance(elem, ImageElement) and elem.src:
                from .render import sample_rendered_color
                return sample_rendered_color(canvas, int(tcx), int(tcy), rendered)
            return elem.color
    return canvas.background_color


def _color_matches_name(hex_color: str, name: str) -> bool:
    """Fuzzy check: does a hex color reasonably match a color name?"""
    hex_color = hex_color.upper().strip()
    r, g, b = _hex_to_rgb(hex_color)
    for exemplar in COLOR_NAME_EXEMPLARS.get(name, []):
        er, eg, eb = _hex_to_rgb(exemplar)
        dist = math.sqrt((r - er) ** 2 + (g - eg) ** 2 + (b - eb) ** 2)
        if dist < COLOR_MATCH_DISTANCE_THRESHOLD:
            return True
    return False


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' to (R, G, B)."""
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        hex_color = "".join(c * 2 for c in hex_color)
    return (
        int(hex_color[0:2], 16),
        int(hex_color[2:4], 16),
        int(hex_color[4:6], 16),
    )


def _relative_luminance(hex_color: str) -> float:
    """WCAG relative luminance of a hex color."""
    r, g, b = _hex_to_rgb(hex_color)

    def linearise(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * linearise(r) + 0.7152 * linearise(g) + 0.0722 * linearise(b)


def _contrast_ratio(fg: str, bg: str) -> float:
    """WCAG contrast ratio between two hex colors."""
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)
