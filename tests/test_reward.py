"""Tests for the reward function sub-scorers."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marketcanvas import Canvas, compute_reward


class TestConstraintScore:
    def test_headline_present(self):
        c = Canvas()
        c.add_element("text", content="BIG SALE", font_size=36)
        r = compute_reward(c, "Create a banner with a headline")
        assert r.constraint_score == 1.0

    def test_headline_missing(self):
        c = Canvas()
        c.add_element("shape")
        r = compute_reward(c, "Create a banner with a headline")
        assert r.constraint_score == 0.0

    def test_cta_button_present(self):
        c = Canvas()
        c.add_element("shape", shape_type="button")
        r = compute_reward(c, "Add a CTA button")
        assert r.constraint_score == 1.0

    def test_yellow_button_check(self):
        c = Canvas()
        c.add_element("shape", shape_type="button", color="#FFD700")
        r = compute_reward(c, "Create a yellow CTA button")
        assert r.constraint_score == 1.0

    def test_wrong_color_button(self):
        c = Canvas()
        c.add_element("shape", shape_type="button", color="#0000FF")
        r = compute_reward(c, "Create a yellow CTA button")
        assert 0.0 < r.constraint_score < 1.0

    def test_no_constraints_in_prompt(self):
        c = Canvas()
        r = compute_reward(c, "Make something nice")
        assert r.constraint_score == 0.5


class TestLayoutScore:
    def test_empty_canvas(self):
        c = Canvas()
        r = compute_reward(c, "anything")
        assert r.layout_score == 0.0

    def test_centered_in_bounds(self):
        c = Canvas()
        c.add_element("shape", x=350, y=275, width=100, height=50)
        r = compute_reward(c, "anything")
        assert r.layout_score > 0.8

    def test_out_of_bounds_penalized(self):
        c = Canvas()
        c.add_element("shape", x=-100, y=-100, width=50, height=50)
        r = compute_reward(c, "anything")
        assert r.layout_score < 0.7
        assert r.details["layout"]["in_bounds_ratio"] == 0.0

    def test_background_layer_excluded_from_overlap(self):
        c = Canvas()
        c.add_element(
            "shape", x=0, y=0, width=800, height=600,
            color="#1A1A2E", shape_type="rectangle",
        )
        c.add_element("text", content="Hi", x=100, y=100, width=100, height=40)
        c.add_element(
            "shape", shape_type="button", x=100, y=300, width=200, height=60,
        )
        r = compute_reward(c, "anything")
        assert r.details["layout"]["non_overlap_ratio"] == 1.0


class TestTextClipping:
    def test_text_fits_in_bbox(self):
        """Text with a generous bounding box should not be clipped."""
        c = Canvas()
        c.add_element(
            "text", content="Hi", font_size=24,
            x=100, y=100, width=400, height=100,
        )
        r = compute_reward(c, "anything")
        assert r.details["layout"]["text_clip_ratio"] == 1.0

    def test_text_overflows_bbox(self):
        """Text with a tiny bounding box should be heavily penalized."""
        c = Canvas()
        c.add_element(
            "text", content="This is a very long headline text",
            font_size=48, x=100, y=100, width=50, height=20,
        )
        r = compute_reward(c, "anything")
        assert r.details["layout"]["text_clip_ratio"] < 0.15

    def test_text_overflows_canvas(self):
        """Text positioned near the edge that overflows the canvas."""
        c = Canvas()
        c.add_element(
            "text", content="OVERFLOW TEST", font_size=48,
            x=600, y=100, width=400, height=100,
        )
        r = compute_reward(c, "anything")
        assert r.details["layout"]["text_clip_ratio"] < 0.6

    def test_mixed_clipped_and_unclipped(self):
        """One clipped, one unclipped → ratio between 0.4 and 0.6."""
        c = Canvas()
        c.add_element(
            "text", content="OK", font_size=16,
            x=10, y=10, width=400, height=100,
        )
        c.add_element(
            "text", content="CLIPPED LONG TEXT HERE",
            font_size=48, x=10, y=200, width=30, height=10,
        )
        r = compute_reward(c, "anything")
        assert 0.4 < r.details["layout"]["text_clip_ratio"] < 0.6


class TestVisualHierarchy:
    def test_correct_hierarchy(self):
        """Large headline at top, smaller body below → high score."""
        c = Canvas()
        c.add_element("text", content="HEADLINE", font_size=48,
                       x=200, y=50, width=400, height=60)
        c.add_element("text", content="Subtitle", font_size=24,
                       x=250, y=150, width=300, height=40)
        c.add_element("text", content="Body text here", font_size=16,
                       x=250, y=220, width=300, height=30)
        r = compute_reward(c, "anything")
        assert r.details["layout"]["hierarchy"] >= 0.9

    def test_inverted_hierarchy(self):
        """Small text at top, huge text at bottom → low score."""
        c = Canvas()
        c.add_element("text", content="tiny", font_size=12,
                       x=350, y=50, width=100, height=20)
        c.add_element("text", content="HUGE", font_size=64,
                       x=200, y=450, width=400, height=80)
        r = compute_reward(c, "anything")
        assert r.details["layout"]["hierarchy"] < 0.5


class TestMargins:
    def test_good_margins(self):
        """Content well inside canvas → high margin score."""
        c = Canvas()
        c.add_element("shape", x=40, y=40, width=200, height=100)
        c.add_element("text", content="Hi", font_size=24,
                       x=40, y=200, width=200, height=40)
        r = compute_reward(c, "anything")
        assert r.details["layout"]["margins"] > 0.7

    def test_tight_margins(self):
        """Content pressed against edges → low margin score."""
        c = Canvas()
        c.add_element("shape", x=2, y=2, width=200, height=100)
        c.add_element("text", content="Edge", font_size=24,
                       x=2, y=550, width=200, height=40)
        r = compute_reward(c, "anything")
        assert r.details["layout"]["margins"] < 0.3


class TestAlignmentEdges:
    def test_aligned_elements(self):
        """Elements sharing left edge → high alignment score."""
        c = Canvas()
        c.add_element("text", content="Title", font_size=36,
                       x=100, y=50, width=300, height=50)
        c.add_element("text", content="Body", font_size=18,
                       x=100, y=120, width=300, height=30)
        c.add_element("shape", shape_type="button",
                       x=100, y=200, width=200, height=50)
        r = compute_reward(c, "anything")
        assert r.details["layout"]["alignment_edges"] == 1.0

    def test_misaligned_elements(self):
        """Elements at random x positions → low alignment score."""
        c = Canvas()
        c.add_element("text", content="A", font_size=24,
                       x=50, y=50, width=100, height=30)
        c.add_element("shape", x=317, y=200, width=150, height=50)
        c.add_element("image", x=583, y=400, width=120, height=80)
        r = compute_reward(c, "anything")
        assert r.details["layout"]["alignment_edges"] < 0.5


class TestContrastScore:
    def test_good_contrast(self):
        c = Canvas(background_color="#FFFFFF")
        c.add_element("text", text_color="#000000", font_size=24)
        r = compute_reward(c, "anything")
        assert r.contrast_score == 1.0

    def test_poor_contrast(self):
        c = Canvas(background_color="#FFFFFF")
        c.add_element("text", text_color="#EEEEEE", font_size=16)
        r = compute_reward(c, "anything")
        # Continuous: ratio 1.16 / threshold 4.5 ≈ 0.26 — bad but not zero
        assert r.contrast_score < 0.3

    def test_no_text_neutral(self):
        c = Canvas()
        c.add_element("shape")
        r = compute_reward(c, "anything")
        assert r.contrast_score == 0.5

    def test_contrast_uses_visual_background(self):
        c = Canvas(background_color="#FFFFFF")
        c.add_element(
            "shape", x=0, y=0, width=800, height=600,
            color="#1A1A2E", shape_type="rectangle",
        )
        c.add_element(
            "text", content="HELLO", text_color="#FFFFFF",
            font_size=36, x=300, y=250, width=200, height=50,
        )
        r = compute_reward(c, "anything")
        assert r.contrast_score == 1.0

    def test_contrast_fallback_to_canvas_bg(self):
        c = Canvas(background_color="#FFFFFF")
        c.add_element(
            "text", content="HI", text_color="#EEEEEE",
            font_size=16, x=10, y=10, width=50, height=30,
        )
        r = compute_reward(c, "anything")
        assert r.contrast_score < 0.3


class TestGridScore:
    def test_grid_aligned_elements(self):
        """Elements placed on grid multiples should score well."""
        c = Canvas()
        # Place elements at multiples of GRID_CELL_SIZE (20)
        c.add_element("text", content="A", x=40, y=40, width=100, height=30)
        c.add_element("shape", x=40, y=100, width=100, height=30)
        c.add_element("shape", x=40, y=160, width=100, height=30)
        r = compute_reward(c, "anything")
        assert r.grid_score > 0.7

    def test_misaligned_elements(self):
        """Elements with wildly inconsistent spacing should score lower."""
        c = Canvas()
        c.add_element("text", content="A", x=13, y=10, width=100, height=30)
        c.add_element("shape", x=57, y=200, width=100, height=30)   # big gap
        c.add_element("shape", x=91, y=210, width=100, height=30)   # tiny gap
        r = compute_reward(c, "anything")
        # Spacing consistency should be poor
        assert r.details["grid"]["spacing_consistency"] < 0.5

    def test_single_element_neutral(self):
        """With fewer than 2 content elements, grid score is neutral."""
        c = Canvas()
        c.add_element("text", content="Solo", x=100, y=100)
        r = compute_reward(c, "anything")
        assert r.grid_score == 0.5

    def test_consistent_spacing_rewarded(self):
        """Evenly spaced elements should get high spacing score."""
        c = Canvas()
        c.add_element("shape", x=100, y=50, width=80, height=30)
        c.add_element("shape", x=100, y=100, width=80, height=30)  # gap=20
        c.add_element("shape", x=100, y=150, width=80, height=30)  # gap=20
        r = compute_reward(c, "anything")
        assert r.details["grid"]["spacing_consistency"] > 0.9


class TestColorfulnessScore:
    def test_monotone_canvas_penalized(self):
        """A single-color canvas should score low on colorfulness."""
        c = Canvas(background_color="#808080")
        # Just a single gray rectangle — no color variation at all
        c.add_element("shape", x=0, y=0, width=800, height=600, color="#808080")
        r = compute_reward(c, "anything")
        assert r.colorfulness_score < 0.5

    def test_colorful_canvas_rewarded(self):
        """A canvas with multiple distinct colors should score well."""
        c = Canvas(background_color="#1A1A2E")
        c.add_element("shape", x=0, y=0, width=800, height=600, color="#1A1A2E")
        c.add_element("text", content="SALE", font_size=48,
                       text_color="#FFFFFF", x=300, y=100, width=200, height=60)
        c.add_element("shape", shape_type="button", color="#FFD700",
                       x=300, y=300, width=200, height=60)
        c.add_element("image", x=50, y=400, width=150, height=100, color="#E94560")
        r = compute_reward(c, "anything")
        assert r.colorfulness_score > 0.5

    def test_cfn_value_in_details(self):
        """The details should include the raw CFN metric."""
        c = Canvas()
        c.add_element("shape", x=100, y=100, width=100, height=100, color="#FF0000")
        c.add_element("shape", x=300, y=100, width=100, height=100, color="#0000FF")
        r = compute_reward(c, "anything")
        assert "colorfulness" in r.details
        assert "cfn" in r.details["colorfulness"]
        assert r.details["colorfulness"]["cfn"] > 0


class TestComplexityScore:
    def test_empty_canvas(self):
        """No content elements → complexity 0."""
        c = Canvas()
        r = compute_reward(c, "anything")
        assert r.complexity_score == 0.0

    def test_single_element_low(self):
        """One element → element_count_score = 1/3, low coverage, 1 type."""
        c = Canvas()
        c.add_element("text", content="Hi", x=350, y=280, width=100, height=40)
        r = compute_reward(c, "anything")
        assert r.complexity_score < 0.4
        assert r.details["complexity"]["content_elements"] == 1
        assert r.details["complexity"]["element_count_score"] < 0.5

    def test_ideal_count_scores_well(self):
        """5+ content elements with diverse types → high count score."""
        c = Canvas()
        c.add_element("text", content="Title", font_size=36, x=200, y=50,
                       width=400, height=60)
        c.add_element("text", content="Sub", font_size=18, x=200, y=130,
                       width=400, height=40)
        c.add_element("text", content="Body", font_size=14, x=200, y=190,
                       width=400, height=30)
        c.add_element("shape", shape_type="button", x=300, y=250,
                       width=200, height=60, color="#FF0000")
        c.add_element("image", x=300, y=400, width=200, height=150,
                       color="#00FF00")
        r = compute_reward(c, "anything")
        assert r.details["complexity"]["element_count_score"] == 1.0
        assert r.details["complexity"]["type_diversity_score"] == 1.0

    def test_coverage_too_low(self):
        """Tiny element on large canvas → low coverage score."""
        c = Canvas()
        c.add_element("text", content=".", font_size=12, x=395, y=295,
                       width=10, height=10)
        c.add_element("shape", x=390, y=310, width=20, height=20)
        c.add_element("image", x=385, y=340, width=30, height=30)
        r = compute_reward(c, "anything")
        assert r.details["complexity"]["coverage_score"] < 0.5

    def test_diverse_types_rewarded(self):
        """All 3 types → type_diversity 1.0; only 1 type → 0.333."""
        c_one = Canvas()
        c_one.add_element("shape", x=100, y=100, width=200, height=200)
        c_one.add_element("shape", x=400, y=100, width=200, height=200)
        c_one.add_element("shape", x=100, y=400, width=200, height=200)
        r_one = compute_reward(c_one, "anything")

        c_all = Canvas()
        c_all.add_element("text", content="X", font_size=24, x=100, y=100,
                           width=200, height=60)
        c_all.add_element("shape", x=100, y=200, width=200, height=200)
        c_all.add_element("image", x=100, y=420, width=200, height=150)
        r_all = compute_reward(c_all, "anything")

        assert r_all.details["complexity"]["type_diversity_score"] > \
               r_one.details["complexity"]["type_diversity_score"]


class TestOverallReward:
    def test_reward_in_range(self):
        c = Canvas()
        c.add_element("text", content="Sale", font_size=36, text_color="#000000")
        c.add_element("shape", shape_type="button", color="#FFD700")
        r = compute_reward(
            c,
            "Create a banner with a headline and a yellow CTA button",
        )
        assert -1.0 <= r.total <= 1.0

    def test_perfect_ish_design(self):
        c = Canvas(background_color="#FFFFFF")
        c.add_element(
            "text", content="SUMMER SALE", font_size=48,
            text_color="#000000", x=200, y=100, width=420, height=60,
        )
        c.add_element(
            "text", content="Save big", font_size=20,
            text_color="#333333", x=300, y=200, width=200, height=40,
        )
        c.add_element(
            "shape", shape_type="button", color="#FFD700",
            x=300, y=300, width=200, height=60,
        )
        c.add_element(
            "image", color="#336699",
            x=300, y=420, width=200, height=120,
        )
        r = compute_reward(
            c,
            "Create a banner with a headline and a yellow CTA button and good contrast",
        )
        assert r.total > 0.0

    def test_zero_weight_skips_computation(self):
        """Scorers with weight=0 should not run and return 0.0."""
        c = Canvas()
        c.add_element("text", content="Hi", font_size=24, text_color="#000000")
        # Only constraint weight is non-zero
        r = compute_reward(c, "Create a headline", weights=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        assert r.layout_score == 0.0
        assert r.contrast_score == 0.0
        assert r.grid_score == 0.0
        assert r.colorfulness_score == 0.0
        assert r.complexity_score == 0.0
        assert "layout" not in r.details
        assert "colorfulness" not in r.details
        assert "complexity" not in r.details
        assert r.constraint_score > 0.0
