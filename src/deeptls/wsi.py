"""Explicit crop-and-pad RGB reading through the existing Aslide backend."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


class AslideWSI:
    """Small context manager around the old project's proprietary-aware reader."""

    def __init__(self, path: str | Path, old_root: str | Path | None = None) -> None:
        self.path = Path(path)
        self.old_root = Path(old_root) if old_root is not None else None
        self.slide: Any | None = None

    def __enter__(self) -> "AslideWSI":
        if self.old_root is not None:
            prepath = self.old_root / "third_party/PrePATH"
            if str(prepath) not in sys.path:
                sys.path.insert(0, str(prepath))
        from Aslide import Slide  # type: ignore

        self.slide = Slide(str(self.path))
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self.slide is not None:
            close = getattr(self.slide, "close", None)
            if close is not None:
                close()
        self.slide = None

    @property
    def dimensions(self) -> tuple[int, int]:
        if self.slide is None:
            raise RuntimeError("WSI is not open")
        width, height = self.slide.level_dimensions[0]
        return int(width), int(height)

    def read_rgb_tile(
        self,
        origin_x: int,
        origin_y: int,
        tile_size: int,
        *,
        level: int = 0,
        pad_value: int = 255,
    ) -> tuple[Any, dict[str, int]]:
        """Read a fixed-size RGB tile and explicitly pad outside-W SI pixels.

        The pad value is an explicit experiment parameter.  The method never
        falls back to a silent all-white tile when the in-WSI read fails.
        """

        if self.slide is None:
            raise RuntimeError("WSI is not open")
        if tile_size <= 0 or not 0 <= pad_value <= 255:
            raise ValueError("invalid tile_size or pad_value")
        from PIL import Image

        width, height = self.dimensions
        x = int(origin_x)
        y = int(origin_y)
        visible_x0 = max(0, x)
        visible_y0 = max(0, y)
        visible_x1 = min(width, x + tile_size)
        visible_y1 = min(height, y + tile_size)
        visible_width = visible_x1 - visible_x0
        visible_height = visible_y1 - visible_y0
        if visible_width <= 0 or visible_height <= 0:
            raise ValueError(f"tile has no WSI intersection: origin=({x},{y}) dims=({width},{height})")
        region = self.slide.read_region(
            (visible_x0, visible_y0),
            int(level),
            (int(visible_width), int(visible_height)),
        ).convert("RGB")
        expected = (int(visible_width), int(visible_height))
        if region.size != expected:
            raise RuntimeError(f"WSI reader returned {region.size}, expected {expected}")
        output = Image.new("RGB", (int(tile_size), int(tile_size)), (pad_value, pad_value, pad_value))
        output.paste(region, (visible_x0 - x, visible_y0 - y))
        return output, {
            "pad_left": visible_x0 - x,
            "pad_top": visible_y0 - y,
            "pad_right": tile_size - (visible_x1 - x),
            "pad_bottom": tile_size - (visible_y1 - y),
            "visible_width": visible_width,
            "visible_height": visible_height,
        }

