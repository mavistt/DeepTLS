# Data and evaluation audit

Train and Val WSI sets asserted disjoint; Test files are never opened. Manifest labels and indices unchanged. 1964 frozen real FCOS Validation candidates, 57 WSI and 549 GT are enforced by the original loader. Existing official center-distance <=2 patch greedy matching retained. Features use H5 upper-left level0 coordinates plus patch_size*downsample/2; read through the existing validated feature loader.

Historical Phase2 uses load_binary_model, which excludes classifier parameters even for a binary continuation checkpoint. This reinitializes the classifier: historical results are preserved, and this round compares fresh same-initialization Phase1 experiments. strict_model restores every binary weight for diagnostics.

The previous recommendation to train on 278 Validation FP is corrected: those rows are evaluation-only. B6 draws exclusively from existing clean Train backgrounds, uniformly over Train WSI.

Center greedy suppression anchors each group to a retained representative, preventing transitive connected-component chain merging. Distances use each WSI patch size in level0 units; physical MPP uniformity is not claimed.
