import sys
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - CPU-only developer environments
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

if torch is not None:
    from deeptls.inference import class_aware_nms, map_tile_boxes_to_wsi, merge_tile_predictions


@unittest.skipIf(torch is None, "torch is unavailable in this developer environment")
class InferenceTests(unittest.TestCase):
    def test_maps_model_input_boxes_to_level0(self):
        boxes = torch.tensor([[0.0, 0.0, 512.0, 512.0]])
        mapped = map_tile_boxes_to_wsi(
            boxes, origin_x=1000, origin_y=2000, tile_size_level0=1024, model_input_size=512
        )
        self.assertTrue(torch.equal(mapped, torch.tensor([[1000.0, 2000.0, 2024.0, 3024.0]])))

    def test_nms_is_class_aware(self):
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]])
        scores = torch.tensor([0.9, 0.8])
        labels = torch.tensor([1, 2])
        keep = class_aware_nms(boxes, scores, labels, iou_threshold=0.5)
        self.assertEqual(keep.tolist(), [0, 1])

    def test_merge_removes_same_class_duplicate_after_mapping(self):
        predictions = [
            {
                "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                "scores": torch.tensor([0.9]),
                "labels": torch.tensor([1]),
                "origin_x": 0,
                "origin_y": 0,
                "tile_size_level0": 1024,
                "model_input_size": 1024,
            },
            {
                "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                "scores": torch.tensor([0.8]),
                "labels": torch.tensor([1]),
                "origin_x": 0,
                "origin_y": 0,
                "tile_size_level0": 1024,
                "model_input_size": 1024,
            },
        ]
        result = merge_tile_predictions(predictions, iou_threshold=0.5)
        self.assertEqual(result["boxes"].shape[0], 1)
        self.assertAlmostEqual(float(result["scores"][0]), 0.9, places=6)


if __name__ == "__main__":
    unittest.main()

