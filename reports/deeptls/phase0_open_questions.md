# TLS / DeepTLS Phase 0 Open Questions

Audit date: 2026-11-26
Project: /data2/lyt/TLS_Detection_Starter

All items below are UNKNOWN / NOT FOUND unless stated otherwise. They are intentionally not inferred.

## Blocking questions

1. What is the authoritative Git repository, branch, and commit for the main TLS project?
   - The project root is not a Git repository.
   - Only a separate nested HookNet experiment repository has identifiable Git history.

2. Which dataset snapshot is authoritative?
   - Current visible artifacts and split files: 284 WSI.
   - Latest existing meeting audit: 281 WSI.
   - The class counts also conflict substantially: current summaries report Primary 2924 and Secondary 2871, while the older audit reports Primary 2179 and Secondary 699.

3. Is the requested reproduction expected to use:
   - the paper's original RGB/cell-mask pipeline, or
   - an adaptation using the existing H-Optimus feature artifacts and XML bounding boxes?

4. Where are the paper-matched cell-level segmentation masks and mask labels?
   - No confirmed DeepTLS cell-mask ground truth, mask checkpoint, or mask manifest was found.

5. Where are the paper-matched RGB tiles, tile extraction settings, and normalization/augmentation rules?
   - The current project routes through PT H-Optimus embeddings and H5 coordinates.

6. Which exact Swin implementation and checkpoint are required?
   - A generic torchvision/timm constructor works.
   - No official Microsoft Swin repository copy, paper-matched source version, or weight provenance was found in the project.

7. Which exact SENet implementation and fusion placement are required?
   - Generic timm senet154 construction works.
   - No paper-specific SENet fusion source or matching checkpoint was found.

8. What are the exact paper-matched training details?
   - Losses, optimizer, learning-rate schedule, batch size, augmentation, image scale, mask targets, detector thresholds, and stopping rule are NOT FOUND.

9. How should existing XML annotations map to cell masks, TLS instances, and the paper's labels?
   - Current parser converts XML polygon extrema into tight bounding boxes for Primary/Secondary TLS.

10. What data integrity policy should be used for missing raw WSI links?
    - The latest audit reports only 242 raw WSI paths existing for its 281-sample snapshot.
    - The current visible linked artifact count is 284.

## Environment questions

11. Detectron2 is not importable. Is Detectron2 required by the intended implementation, or is torchvision Mask R-CNN acceptable?

12. cuCIM is not importable. Is cuCIM required for WSI access, or is the existing OpenSlide/Aslide path authoritative?

13. Is the installed PyTorch 2.3.0+cu121 environment the intended environment for the reproduction?

14. Are the visible GPU allocations stable enough for later experiments?
    - GPU memory was occupied by other host processes at audit time.
    - No TLS project process was active.

## Historical-artifact questions

15. Which historical checkpoint and metric files, if any, are authoritative baselines?
    - Existing artifacts belong to multiple FCOS/VFNet/Candidate-MIL experiments.
    - They must not be labeled DeepTLS results without provenance.

16. Are data/splits, data/splits_v2, or data/splits_v3 the intended split family?
    - All currently visible families have 284 rows but different allocations.

17. Should existing reports be treated as immutable historical evidence only?
    - This audit did not modify them.

## Gate

Phase 0 remains BLOCKED until the authoritative code/data snapshot and the missing DeepTLS inputs/provenance are identified. No Phase 1 work should begin before these questions are resolved.
