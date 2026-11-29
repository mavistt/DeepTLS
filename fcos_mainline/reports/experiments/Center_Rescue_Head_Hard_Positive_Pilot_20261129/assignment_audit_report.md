# FCOS Positive Assignment Audit

- Scope: full Train Split V2; Validation GT was not used.
- Model: historical E11 SingleClassTLSFCOS checkpoint; assignment gates reproduced from SupportAwareMaskedFCOS / torchvision FCOS.
- Runtime: torch 2.3.0+cu121, torchvision 0.18.0+cu121; checkpoint provenance records torch 2.3.0 / torchvision 0.18.0.

## Summary

- Train WSI: 195
- Train GT: 2048
- GT with zero valid official positives: 108
- GT with zero official positives: 6
- Official positives: 20702
- Valid positives after support mask: 19064

## Interpretation rule

- `no_official_positive` indicates a target-assignment issue under the historical FCOS gates.
- `empty_positive_only` indicates official assignment exists but all assigned cells are unobserved Feature cells and are removed by the support-aware loss mask.
- These are assignment/support diagnostics, not evidence that a different assigner will improve recall without a controlled experiment.
