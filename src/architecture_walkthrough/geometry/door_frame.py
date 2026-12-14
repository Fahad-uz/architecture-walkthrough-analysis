"""Door frame dimensions shared by the preview and walkthrough planner."""

from __future__ import annotations

import math

from architecture_walkthrough.geometry.models import Point2D, WallSegment

# Match build_door_assets in the standalone Blender script.
JAMB_WIDTH_M = 0.06
JAMB_DEPTH_FACTOR = 1.15


def jamb_centers(wall: WallSegment, start_m: float, end_m: float) -> tuple[Point2D, Point2D]:
    """Place both jambs inside the clipped opening interval along the wall."""
    angle = math.atan2(wall.end.y - wall.start.y, wall.end.x - wall.start.x)

    def at(offset: float) -> Point2D:
        return Point2D(
            x=wall.start.x + math.cos(angle) * offset,
            y=wall.start.y + math.sin(angle) * offset,
        )

    return at(start_m + JAMB_WIDTH_M / 2), at(end_m - JAMB_WIDTH_M / 2)
