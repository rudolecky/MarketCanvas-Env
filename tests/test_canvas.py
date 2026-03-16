"""Tests for the Canvas data model, grouping, and templates."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from marketcanvas import (
    Canvas, TextElement, ShapeElement, ImageElement, GroupElement,
    create_canvas_from_template, list_templates,
)


class TestCanvasCRUD:
    def test_add_and_get_element(self):
        c = Canvas()
        elem = c.add_element("text", content="Hello", x=10, y=20)
        assert isinstance(elem, TextElement)
        assert c.get_element(elem.id) is elem
        assert c.element_count == 1

    def test_remove_element(self):
        c = Canvas()
        elem = c.add_element("shape")
        assert c.remove_element(elem.id) is True
        assert c.element_count == 0
        assert c.remove_element("nonexistent") is False

    def test_update_element(self):
        c = Canvas()
        elem = c.add_element("text", content="Old", x=0, y=0)
        updated = c.update_element(elem.id, content="New", x=50)
        assert updated.content == "New"
        assert updated.x == 50

    def test_update_invalid_attr(self):
        c = Canvas()
        elem = c.add_element("shape")
        with pytest.raises(AttributeError):
            c.update_element(elem.id, nonexistent_field=42)

    def test_update_nonexistent(self):
        c = Canvas()
        assert c.update_element("fake_id", x=10) is None

    def test_clear(self):
        c = Canvas()
        c.add_element("text")
        c.add_element("shape")
        c.clear()
        assert c.element_count == 0

    def test_z_ordering(self):
        c = Canvas()
        a = c.add_element("text", content="First")
        b = c.add_element("shape")
        elements = c.elements
        assert elements[0].id == a.id
        assert elements[1].id == b.id

    def test_elements_by_type(self):
        c = Canvas()
        c.add_element("text")
        c.add_element("text")
        c.add_element("shape")
        assert len(c.elements_by_type("text")) == 2
        assert len(c.elements_by_type("shape")) == 1
        assert len(c.elements_by_type("image")) == 0

    def test_to_dict(self):
        c = Canvas()
        c.add_element("text", content="Hi")
        d = c.to_dict()
        assert d["width"] == 800
        assert d["element_count"] == 1
        assert d["elements"][0]["content"] == "Hi"


class TestElementOverlap:
    def test_overlap_true(self):
        c = Canvas()
        a = c.add_element("shape", x=0, y=0, width=100, height=100)
        b = c.add_element("shape", x=50, y=50, width=100, height=100)
        assert a.overlaps(b)

    def test_overlap_false(self):
        c = Canvas()
        a = c.add_element("shape", x=0, y=0, width=50, height=50)
        b = c.add_element("shape", x=200, y=200, width=50, height=50)
        assert not a.overlaps(b)

    def test_edge_touching_no_overlap(self):
        c = Canvas()
        a = c.add_element("shape", x=0, y=0, width=100, height=100)
        b = c.add_element("shape", x=100, y=0, width=100, height=100)
        assert not a.overlaps(b)


class TestVisualProperties:
    def test_default_opacity(self):
        c = Canvas()
        elem = c.add_element("shape")
        assert elem.opacity == 1.0

    def test_set_opacity(self):
        c = Canvas()
        elem = c.add_element("shape", opacity=0.5)
        assert elem.opacity == 0.5

    def test_border(self):
        c = Canvas()
        elem = c.add_element("shape", border_color="#FF0000", border_width=2.0)
        assert elem.has_border
        assert elem.border_color == "#FF0000"

    def test_no_border_by_default(self):
        c = Canvas()
        elem = c.add_element("shape")
        assert not elem.has_border

    def test_shadow(self):
        c = Canvas()
        elem = c.add_element("shape", shadow_color="#000000")
        assert elem.has_shadow

    def test_rotation(self):
        c = Canvas()
        elem = c.add_element("text", rotation=45.0)
        assert elem.rotation == 45.0

    def test_border_radius(self):
        c = Canvas()
        elem = c.add_element("shape", border_radius=12.0)
        assert elem.border_radius == 12.0


class TestTextRealism:
    def test_font_family(self):
        c = Canvas()
        elem = c.add_element("text", font_family="serif")
        assert elem.font_family == "serif"

    def test_font_weight(self):
        c = Canvas()
        elem = c.add_element("text", font_weight="bold")
        assert elem.font_weight == "bold"

    def test_text_align(self):
        c = Canvas()
        elem = c.add_element("text", text_align="center")
        assert elem.text_align == "center"

    def test_defaults(self):
        c = Canvas()
        elem = c.add_element("text")
        assert elem.font_family == "sans"
        assert elem.font_weight == "normal"
        assert elem.text_align == "left"


class TestGrouping:
    def test_create_group(self):
        c = Canvas()
        a = c.add_element("text", content="A", x=10, y=10, width=80, height=30)
        b = c.add_element("shape", x=10, y=50, width=80, height=30)
        group = c.group_elements([a.id, b.id], name="Header")
        assert isinstance(group, GroupElement)
        assert len(group.children) == 2
        assert a.group_id == group.id
        assert b.group_id == group.id
        assert group.name == "Header"

    def test_group_bounds(self):
        c = Canvas()
        a = c.add_element("shape", x=100, y=100, width=50, height=50)
        b = c.add_element("shape", x=200, y=200, width=50, height=50)
        group = c.group_elements([a.id, b.id])
        # Group bounds include 12px padding around children
        from marketcanvas.constants import GROUP_PADDING
        assert group.x == 100 - GROUP_PADDING
        assert group.y == 100 - GROUP_PADDING
        assert group.width == 150 + 2 * GROUP_PADDING
        assert group.height == 150 + 2 * GROUP_PADDING

    def test_move_group(self):
        c = Canvas()
        a = c.add_element("shape", x=100, y=100, width=50, height=50)
        b = c.add_element("shape", x=200, y=200, width=50, height=50)
        group = c.group_elements([a.id, b.id])
        c.move_group(group.id, 0, 0)
        # Group padding means first child starts at GROUP_PADDING inside
        from marketcanvas.constants import GROUP_PADDING
        assert a.x == GROUP_PADDING
        assert a.y == GROUP_PADDING
        assert b.x == 100 + GROUP_PADDING
        assert b.y == 100 + GROUP_PADDING

    def test_ungroup(self):
        c = Canvas()
        a = c.add_element("text", content="A")
        b = c.add_element("shape")
        group = c.group_elements([a.id, b.id])
        gid = group.id
        assert c.ungroup(gid)
        assert c.get_element(gid) is None
        assert a.group_id == ""
        assert b.group_id == ""
        # Children still exist
        assert c.get_element(a.id) is not None

    def test_remove_grouped_child(self):
        c = Canvas()
        a = c.add_element("text")
        b = c.add_element("shape")
        group = c.group_elements([a.id, b.id])
        c.remove_element(a.id)
        assert a.id not in group.children

    def test_invalid_group_ids(self):
        c = Canvas()
        a = c.add_element("text")
        result = c.group_elements([a.id, "nonexistent"])
        assert result is None

    def test_group_needs_two(self):
        """Action layer enforces >= 2 elements; canvas layer allows it
        but the action dispatch should reject."""
        from marketcanvas.actions import dispatch
        c = Canvas()
        a = c.add_element("text")
        result = dispatch(c, {"action": "group_elements", "element_ids": [a.id]})
        assert not result.success


class TestTemplates:
    def test_sale_banner(self):
        c = create_canvas_from_template("sale_banner")
        assert c.width == 800
        assert c.height == 600
        assert c.element_count > 0
        assert any(isinstance(e, ShapeElement) and e.shape_type == "button"
                    for e in c.elements)
        assert any(isinstance(e, TextElement) for e in c.elements)

    def test_social_post(self):
        c = create_canvas_from_template("social_post")
        assert c.width == 800
        assert c.height == 600

    def test_unknown_template(self):
        with pytest.raises(ValueError):
            create_canvas_from_template("nonexistent_template")

    def test_list_templates(self):
        templates = list_templates()
        assert "sale_banner" in templates
        assert "social_post" in templates
        assert "presentation_slide" in templates
        assert "youtube_thumbnail" in templates

    def test_all_templates_are_800x600(self):
        for name in list_templates():
            c = create_canvas_from_template(name)
            assert c.width == 800 and c.height == 600, (
                f"Template '{name}' is {c.width}x{c.height}, expected 800x600"
            )
