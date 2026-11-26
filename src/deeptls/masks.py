"""Polygon clipping and on-demand rasterization for RGB tile targets."""

from __future__ import annotations

from typing import Iterable


Point = tuple[float, float]


def polygon_area(points: Iterable[Point]) -> float:
    values = list(points)
    if len(values) < 3:
        return 0.0
    return abs(
        sum(
            values[index][0] * values[(index + 1) % len(values)][1]
            - values[(index + 1) % len(values)][0] * values[index][1]
            for index in range(len(values))
        )
        / 2.0
    )


def _intersect(start: Point, end: Point, edge: str, value: float) -> Point:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if edge in {"left", "right"}:
        if dx == 0:
            return (value, start[1])
        ratio = (value - start[0]) / dx
        return (value, start[1] + ratio * dy)
    if dy == 0:
        return (start[0], value)
    ratio = (value - start[1]) / dy
    return (start[0] + ratio * dx, value)


def _inside(point: Point, edge: str, value: float) -> bool:
    if edge == "left":
        return point[0] >= value
    if edge == "right":
        return point[0] <= value
    if edge == "top":
        return point[1] >= value
    return point[1] <= value


def clip_polygon(points: Iterable[Iterable[float]], width: int, height: int) -> list[list[float]]:
    """Clip a polygon to a tile rectangle using Sutherland-Hodgman."""

    output: list[Point] = [(float(point[0]), float(point[1])) for point in points]
    if len(output) < 3:
        return []
    for edge, value in (("left", 0.0), ("right", float(width)), ("top", 0.0), ("bottom", float(height))):
        if not output:
            break
        clipped: list[Point] = []
        previous = output[-1]
        previous_inside = _inside(previous, edge, value)
        for current in output:
            current_inside = _inside(current, edge, value)
            if current_inside:
                if not previous_inside:
                    clipped.append(_intersect(previous, current, edge, value))
                clipped.append(current)
            elif previous_inside:
                clipped.append(_intersect(previous, current, edge, value))
            previous = current
            previous_inside = current_inside
        output = clipped
    cleaned: list[list[float]] = []
    for point in output:
        value = [float(point[0]), float(point[1])]
        if not cleaned or value != cleaned[-1]:
            cleaned.append(value)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned if polygon_area((point[0], point[1]) for point in cleaned) > 0 else []


def polygon_bbox(points: Iterable[Iterable[float]]) -> tuple[float, float, float, float] | None:
    values = [[float(point[0]), float(point[1])] for point in points]
    if not values:
        return None
    return (
        min(point[0] for point in values),
        min(point[1] for point in values),
        max(point[0] for point in values),
        max(point[1] for point in values),
    )


def rasterize_polygon(points: Iterable[Iterable[float]], width: int, height: int):
    """Return a uint8 mask using PIL, without requiring a new image backend."""

    from PIL import Image, ImageDraw
    import numpy as np

    mask = Image.new("L", (int(width), int(height)), 0)
    values = [(int(round(float(point[0]))), int(round(float(point[1])))) for point in points]
    if len(values) >= 3:
        ImageDraw.Draw(mask).polygon(values, outline=1, fill=1)
    return np.asarray(mask, dtype=np.uint8)

