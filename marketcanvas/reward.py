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
    REWARD_CURVE_EXPONENT,
    ELEMENT_COUNT_CLUTTER,
    ELEMENT_COUNT_IDEAL,
    ELEMENT_COUNT_MAX,
    ELEMENT_TYPE_COUNT,
    GRID_CELL_SIZE,
    GRID_SNAP_TOLERANCE,
    HEADLINE_MIN_FONT_SIZE,
    NEUTRAL_SCORE,
    REWARD_WEIGHTS,
    SPACING_TOLERANCE,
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

    cs = _constraint_score(canvas, target_prompt, details) if w_c > 0 else 0.0
    ls = _layout_score(canvas, details) if w_l > 0 else 0.0
    ct = _contrast_score(canvas, details) if w_ct > 0 else 0.0
    gs = _grid_score(canvas, details) if w_g > 0 else 0.0
    cf = _colorfulness_score(canvas, details) if w_cf > 0 else 0.0
    cx = _complexity_score(canvas, details) if w_cx > 0 else 0.0

    raw = w_c * cs + w_l * ls + w_ct * ct + w_g * gs + w_cf * cf + w_cx * cx

    # Critical failure multiplier: structural failures (missing constraints,
    # broken layout, unreadable contrast) drag the total toward -1.
    # Only scores below CRITICAL_FAILURE_THRESHOLD trigger a penalty;
    # moderate scores (0.4–1.0) pass through unpunished.
    critical_scores = [s for s, w in zip(
        [cs, ls, ct], [w_c, w_l, w_ct]
    ) if w > 0]
    if critical_scores:
        critical_min = min(critical_scores)
        if critical_min < CRITICAL_FAILURE_THRESHOLD:
            penalty = (critical_min / CRITICAL_FAILURE_THRESHOLD) ** CRITICAL_PENALTY_EXPONENT
            raw *= penalty

    # Power curve: compress mediocre raw scores toward 0 so that only
    # genuinely good designs achieve positive final rewards.
    raw = raw ** REWARD_CURVE_EXPONENT

    total = 2.0 * raw - 1.0  # map to [-1, 1]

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

    # c) Horizontal centering reward (content elements only)
    elems_for_centering = elements if elements else all_elements
    canvas_cx = canvas.width / 2
    max_dist = canvas.width / 2
    avg_offset = (
        sum(abs(e.center()[0] - canvas_cx) for e in elems_for_centering)
        / len(elems_for_centering)
    )
    centering = 1.0 - min(avg_offset / max_dist, 1.0)
    sub_scores.append(centering)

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

    # Overlap is a multiplicative penalty: complete overlap makes the
    # layout unusable regardless of other properties.
    # Text clipping is additive: it's a quality issue, not structural failure.
    score = sum(sub_scores) / len(sub_scores)
    score *= overlap_ratio

    details["layout"] = {
        "in_bounds_ratio": round(bounds_ratio, 3),
        "non_overlap_ratio": round(overlap_ratio, 3),
        "centering": round(centering, 3),
        "text_clip_ratio": round(text_clip_ratio, 3),
        "clipped_texts": clip_details,
    }
    return score


# ── 3. Accessibility / contrast ───────────────────────────────────────────────


def _contrast_score(canvas: Canvas, details: dict) -> float:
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

    # Pre-render once if any image element has a real src — this avoids
    # rendering per text element in _find_visual_background.
    has_real_images = any(
        isinstance(e, ImageElement) and e.src for e in non_text
    )
    rendered = None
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


def _colorfulness_score(canvas: Canvas, details: dict) -> float:
    """Score perceptual colorfulness using the Hasler & Süsstrunk metric.

    The CFN metric operates on the rendered pixel array.  We compute it
    in opponent colour space:
        rg = R - G
        yb = 0.5*(R + G) - B
        CFN = sqrt(σ_rg² + σ_yb²) + 0.3 * sqrt(μ_rg² + μ_yb²)

    Designs with CFN in [CFN_LOW, CFN_HIGH] receive full marks.  Values
    outside this range are tapered linearly to 0, penalising both
    monotone designs (too low) and garish ones (too high).
    """
    from .render import render_to_image

    img = render_to_image(canvas)
    arr = np.array(img).astype(np.float64)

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
        score = 1.0
    elif cfn < CFN_LOW:
        score = max(0.0, 1.0 - (CFN_LOW - cfn) / CFN_TAPER)
    else:
        score = max(0.0, 1.0 - (cfn - CFN_HIGH) / CFN_TAPER)

    details["colorfulness"] = {
        "cfn": round(cfn, 2),
        "target_range": [CFN_LOW, CFN_HIGH],
        "score": round(score, 4),
    }
    return score


# ── 6. Design complexity ──────────────────────────────────────────────────────


def _complexity_score(canvas: Canvas, details: dict) -> float:
    """Score design complexity: element count, canvas coverage, type diversity.

    This prevents trivially simple designs (e.g. one centered text element)
    from achieving high overall scores.  Three sub-components:

      a) Element count — ramp up to ELEMENT_COUNT_IDEAL, plateau to
         ELEMENT_COUNT_MAX, then taper down to penalise clutter.
      b) Canvas coverage — fraction of canvas area covered by content
         elements.  Rewards designs in the [15%, 80%] range.
      c) Type diversity — fraction of distinct content element types
         present (text, shape, image).  Having all three → 1.0.
    """
    elements = _content_elements(canvas)
    n = len(elements)

    if n == 0:
        details["complexity"] = {
            "element_count_score": 0.0,
            "coverage_score": 0.0,
            "type_diversity_score": 0.0,
            "content_elements": 0,
        }
        return 0.0

    # a) Element count
    if n < ELEMENT_COUNT_IDEAL:
        count_score = n / ELEMENT_COUNT_IDEAL
    elif n <= ELEMENT_COUNT_MAX:
        count_score = 1.0
    elif n < ELEMENT_COUNT_CLUTTER:
        count_score = 1.0 - (n - ELEMENT_COUNT_MAX) / (
            ELEMENT_COUNT_CLUTTER - ELEMENT_COUNT_MAX
        )
    else:
        count_score = 0.0

    # b) Canvas coverage
    canvas_area = canvas.width * canvas.height
    content_area = sum(e.width * e.height for e in elements)
    coverage = min(content_area / canvas_area, 1.0) if canvas_area > 0 else 0.0

    if COVERAGE_LOW <= coverage <= COVERAGE_HIGH:
        coverage_score = 1.0
    elif coverage < COVERAGE_LOW:
        coverage_score = coverage / COVERAGE_LOW if COVERAGE_LOW > 0 else 0.0
    else:
        # Above COVERAGE_HIGH — gentle taper
        coverage_score = max(0.0, 1.0 - (coverage - COVERAGE_HIGH) / (1.0 - COVERAGE_HIGH))

    # c) Type diversity
    types_present = set(e.element_type for e in elements)
    type_diversity = len(types_present) / ELEMENT_TYPE_COUNT

    score = (count_score + coverage_score + type_diversity) / 3.0
    details["complexity"] = {
        "element_count_score": round(count_score, 3),
        "coverage_score": round(coverage_score, 3),
        "coverage_fraction": round(coverage, 3),
        "type_diversity_score": round(type_diversity, 3),
        "types_present": sorted(types_present),
        "content_elements": n,
    }
    return score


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
