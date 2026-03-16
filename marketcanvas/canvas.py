"""Canvas: the central data model holding all elements."""

from __future__ import annotations

from dataclasses import dataclass, field

from .constants import CANVAS_WIDTH, CANVAS_HEIGHT, CANVAS_BACKGROUND_COLOR
from .elements import CanvasElement, GroupElement, create_element


@dataclass
class Canvas:
    """A 2-D design canvas that stores and manages elements."""

    width: int = CANVAS_WIDTH
    height: int = CANVAS_HEIGHT
    background_color: str = CANVAS_BACKGROUND_COLOR
    _elements: dict[str, CanvasElement] = field(default_factory=dict)
    _next_z: int = field(default=1, repr=False)

    # ── CRUD ──────────────────────────────────────────────────────────────

    def add_element(self, element_type: str, **kwargs) -> CanvasElement:
        """Create an element and add it to the canvas. Returns the element."""
        if "z_index" not in kwargs:
            kwargs["z_index"] = self._next_z
            self._next_z += 1
        elem = create_element(element_type, **kwargs)
        self._elements[elem.id] = elem
        return elem

    def remove_element(self, element_id: str) -> bool:
        """Remove an element by id. Returns True if found.

        If the element belongs to a group, it is also removed from that
        group's children list.  If a *group* is removed, its children
        are un-grouped (their ``group_id`` is cleared) but not deleted.
        """
        elem = self._elements.get(element_id)
        if elem is None:
            return False

        # Un-parent from group
        if elem.group_id:
            parent = self._elements.get(elem.group_id)
            if isinstance(parent, GroupElement) and element_id in parent.children:
                parent.children.remove(element_id)

        # If it's a group, un-group children
        if isinstance(elem, GroupElement):
            for cid in elem.children:
                child = self._elements.get(cid)
                if child is not None:
                    child.group_id = ""

        del self._elements[element_id]
        return True

    def get_element(self, element_id: str) -> CanvasElement | None:
        """Return an element by ID, or None if not found."""
        return self._elements.get(element_id)

    def update_element(self, element_id: str, **kwargs) -> CanvasElement | None:
        """Update arbitrary fields on an element. Returns the updated element."""
        elem = self._elements.get(element_id)
        if elem is None:
            return None
        for key, value in kwargs.items():
            if not hasattr(elem, key):
                raise AttributeError(
                    f"Element {element_id} ({type(elem).__name__}) "
                    f"has no attribute '{key}'"
                )
            setattr(elem, key, value)
        return elem

    def clear(self) -> None:
        """Remove all elements."""
        self._elements.clear()
        self._next_z = 1

    # ── Grouping ──────────────────────────────────────────────────────────

    def group_elements(self, element_ids: list[str], name: str = "") -> GroupElement | None:
        """Create a group containing the given element IDs.

        Returns the new GroupElement, or None if any ID is invalid.
        Children that already belong to another group are re-parented.
        """
        children = []
        for eid in element_ids:
            elem = self._elements.get(eid)
            if elem is None:
                return None
            children.append(elem)

        group = self.add_element("group", name=name, children=list(element_ids))
        assert isinstance(group, GroupElement)

        for elem in children:
            # Remove from old group if any
            if elem.group_id:
                old_parent = self._elements.get(elem.group_id)
                if isinstance(old_parent, GroupElement) and elem.id in old_parent.children:
                    old_parent.children.remove(elem.id)
            elem.group_id = group.id

        # Auto-compute bounding box
        self._recompute_group_bounds(group)
        return group

    def ungroup(self, group_id: str) -> bool:
        """Dissolve a group: un-parent children and remove the group element."""
        group = self._elements.get(group_id)
        if not isinstance(group, GroupElement):
            return False
        return self.remove_element(group_id)

    def move_group(self, group_id: str, new_x: float, new_y: float) -> GroupElement | None:
        """Move a group to (new_x, new_y), offsetting all children by the delta."""
        group = self._elements.get(group_id)
        if not isinstance(group, GroupElement):
            return None
        dx = new_x - group.x
        dy = new_y - group.y
        group.x = new_x
        group.y = new_y
        for cid in group.children:
            child = self._elements.get(cid)
            if child is not None:
                child.x += dx
                child.y += dy
        return group

    def _recompute_group_bounds(self, group: GroupElement) -> None:
        """Set the group's (x, y, width, height) to the bounding box of its children plus padding."""
        from .constants import GROUP_PADDING
        if not group.children:
            return
        xs, ys, x2s, y2s = [], [], [], []
        for cid in group.children:
            c = self._elements.get(cid)
            if c is None:
                continue
            xs.append(c.x)
            ys.append(c.y)
            x2s.append(c.x + c.width)
            y2s.append(c.y + c.height)
        if xs:
            group.x = min(xs) - GROUP_PADDING
            group.y = min(ys) - GROUP_PADDING
            group.width = max(x2s) - min(xs) + 2 * GROUP_PADDING
            group.height = max(y2s) - min(ys) + 2 * GROUP_PADDING

    # ── Queries ───────────────────────────────────────────────────────────

    @property
    def elements(self) -> list[CanvasElement]:
        """All elements sorted by z-index (painter's order)."""
        return sorted(self._elements.values(), key=lambda e: e.z_index)

    @property
    def element_count(self) -> int:
        """Total number of elements on the canvas."""
        return len(self._elements)

    def elements_by_type(self, element_type: str) -> list[CanvasElement]:
        """Return all elements matching the given type string."""
        return [e for e in self.elements if e.element_type == element_type]

    @property
    def groups(self) -> list[GroupElement]:
        """Return all group elements."""
        return [e for e in self.elements if isinstance(e, GroupElement)]

    def to_dict(self) -> dict:
        """Full canvas state as a JSON-serialisable dict."""
        return {
            "width": self.width,
            "height": self.height,
            "background_color": self.background_color,
            "element_count": self.element_count,
            "elements": [e.to_dict() for e in self.elements],
        }
