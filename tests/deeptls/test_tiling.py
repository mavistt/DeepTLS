import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from deeptls.tiling import centered_tile_origin, instance_id, tile_id
from deeptls.masks import clip_polygon, rasterize_polygon


class TilingTests(unittest.TestCase):
    def test_centered_origin_is_clamped_when_image_is_larger(self):
        self.assertEqual(centered_tile_origin(500.0, 700.0, 256, 1000, 1000), (372, 572))
        self.assertEqual(centered_tile_origin(2.0, 3.0, 256, 1000, 1000), (0, 0))
        self.assertEqual(centered_tile_origin(999.0, 999.0, 256, 1000, 1000), (744, 744))


    def test_small_image_uses_zero_origin_for_explicit_padding(self):
        self.assertEqual(centered_tile_origin(10.0, 20.0, 1024, 512, 768), (0, 0))


    def test_tile_and_instance_ids_are_stable(self):
        row = {"wsi_id": "slide", "source_xml": "Primary TLS.xml", "object_index_0": "4"}
        self.assertEqual(tile_id("slide", 12, 34, 1024), "slide__x12__y34__s1024")
        self.assertEqual(instance_id(row), "slide::Primary TLS.xml::4")

    def test_polygon_clip_and_rasterize(self):
        clipped = clip_polygon([[-2, 2], [6, 2], [6, 6], [-2, 6]], 4, 4)
        self.assertTrue(all(0 <= value <= 4 for point in clipped for value in point))
        self.assertGreater(float(rasterize_polygon(clipped, 4, 4).sum()), 0)


if __name__ == "__main__":
    unittest.main()

