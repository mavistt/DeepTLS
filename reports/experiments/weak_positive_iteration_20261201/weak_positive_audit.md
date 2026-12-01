# Weak positive audit

Footprints use H5 level0 coordinates and patch_size*downsample. Intersection coverage uses union geometry, not summed overlapping areas. Strong rows retain historical labels; conflicting background Bags and multi-GT ambiguity are excluded from Weak sampling. Conservative thresholds are 0.25 for maximum single-Patch fraction and Polygon union coverage; moderate thresholds are 0.10. These are Train-only geometry screens, not histological verification.

{
  "train_only": true,
  "test_used": false,
  "main_quality": "conservative",
  "min_max_patch_fraction": 0.25,
  "min_union_polygon_coverage": 0.25,
  "dominance_max_other_over_target": 0.5,
  "main_source": "real_fcos_proposal",
  "strong_unchanged": true,
  "selected_rows": 395,
  "selected_gt": 323,
  "feasible": true,
  "reason_counts": {
    "historical_strong": 3019,
    "multi_gt_ambiguous": 412,
    "conservative_weak": 767,
    "moderate_weak": 64,
    "insufficient_footprint_evidence": 52,
    "no_valid_polygon_support": 2701,
    "strong_support_outside_current_manifest": 1041,
    "uncertain": 694,
    "conflicts_with_existing_background": 87,
    "same_bag_as_strong": 7
  },
  "manifest_sha256": "1d8d4721ada104510c991c1e28a36c11e10969cdde5b7abd1bf16e6d18d60a5d",
  "shapely": "2.1.2"
}

[
  {
    "patch_coverage_threshold": 0.1,
    "union_polygon_threshold": 0.1,
    "source": "real_fcos_proposal",
    "rows": 455,
    "unique_gt": 366,
    "wsi": 124,
    "median_bag_size": 31.0,
    "mean_union_coverage": 0.7760450073213623
  },
  {
    "patch_coverage_threshold": 0.1,
    "union_polygon_threshold": 0.1,
    "source": "gt_derived_proposal",
    "rows": 358,
    "unique_gt": 358,
    "wsi": 110,
    "median_bag_size": 20.0,
    "mean_union_coverage": 0.9626489602951817
  },
  {
    "patch_coverage_threshold": 0.25,
    "union_polygon_threshold": 0.25,
    "source": "real_fcos_proposal",
    "rows": 395,
    "unique_gt": 323,
    "wsi": 114,
    "median_bag_size": 28.0,
    "mean_union_coverage": 0.8695103727770656
  },
  {
    "patch_coverage_threshold": 0.25,
    "union_polygon_threshold": 0.25,
    "source": "gt_derived_proposal",
    "rows": 354,
    "unique_gt": 354,
    "wsi": 110,
    "median_bag_size": 20.0,
    "mean_union_coverage": 0.9692768094863796
  },
  {
    "patch_coverage_threshold": 0.5,
    "union_polygon_threshold": 0.5,
    "source": "real_fcos_proposal",
    "rows": 327,
    "unique_gt": 277,
    "wsi": 107,
    "median_bag_size": 25.0,
    "mean_union_coverage": 0.9476555201418794
  },
  {
    "patch_coverage_threshold": 0.5,
    "union_polygon_threshold": 0.5,
    "source": "gt_derived_proposal",
    "rows": 321,
    "unique_gt": 321,
    "wsi": 107,
    "median_bag_size": 20.0,
    "mean_union_coverage": 0.9837680828526515
  }
]