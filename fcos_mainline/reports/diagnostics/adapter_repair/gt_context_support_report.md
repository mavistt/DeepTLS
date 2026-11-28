# GT Context Support Audit

本报告基于正式 281 张 WSI、正式 Train/Val/Test split、H5 坐标和现行 XML parser。没有读取或修改 Feature tensor。

## Geometry

- FCOS level: one level, anchor size 2 cells, center sampling radius 1.0.
- Theoretical input radius: 7 cells (two adapter 3x3 + one torchvision FPN 3x3 + four FCOS head 3x3).
- Distance is chessboard/Chebyshev distance, matching the square support of stacked 3x3 convolutions.
- Direct support means at least one official positive anchor has a valid Feature cell.
- Contextual support means no valid positive anchor exists, but a valid Feature cell lies within the exact theoretical receptive-field radius of an official positive anchor.
- The categories below are disjoint and therefore may be summed; they are not the same as the overlapping historical uncovered/empty-cell counts.

## Overall result

- Formal slides: 281
- GT rows: 2878 (expected 2878)
- Direct Feature Support: 2744
- Contextual Feature Support: 108
- No Sufficient Feature Context: 18
- No Official Positive Assignment: 8

## Interpretation

GTs in Direct or Contextual support have an input path into the current FCOS computation graph. GTs in No Sufficient Feature Context do not have a valid input cell in the exact one-level theoretical receptive field, so the present frozen sampling cannot be expected to learn their visual evidence reliably.
The CSV contains per-GT distances, patch intersection count, official/valid positive counts, collision-relevant cell coordinates, and pairwise-candidate diagnostics.
