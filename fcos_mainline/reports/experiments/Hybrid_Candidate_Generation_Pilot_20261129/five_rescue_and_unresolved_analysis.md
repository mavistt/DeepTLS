# Five Center-rescued GTs and 79 Unresolved GTs — Root Cause Analysis

## Scope and rules

- Reused the completed 57-WSI raw Grid cache and the same threshold `0.20`, one-to-one matching, and Center Hit tolerance as the Hybrid complementarity audit.
- No new forward, Feature extraction, training, or Validation-GT-based candidate filtering was performed.
- Raw response statistics are measured inside a `2 × patch_size_level0` neighborhood around the GT box center. These are diagnostic associations, not causal labels.
- `dedup_distance_level0=1956.4` is the Train-derived Center peak scale from the prior pilot.

## Complementarity audit

| Group | Count | Meaning |
|---|---:|---|
| Both hit | 430 | Epoch6 hit, Center hit |
| Epoch6 only | 35 | Epoch6 hit, Center miss |
| Center rescue | 5 | Epoch6 miss, Center hit |
| Unresolved | 79 | Epoch6 miss, Center miss |

## Checkpoint scope clarification

- The 5/79 partition above is the formal `B_Epoch6_FCOS` versus `C_E11_Center` comparison.
- Among the 5 Epoch6 rescues, the original E11 FCOS already had Center Hit for 3; therefore 2 are new rescues relative to both E11 and Epoch6.
- Among the 79 Epoch6 unresolved GTs, the original E11 FCOS had Center Hit for 4; therefore 75 remain unresolved across E11, Epoch6, and Center.

## The five independent rescues

| WSI | GT | Class | Size | Target patches | Max cls | Max ctr | Max joint | Center score | Center distance | Epoch6 best IoU |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| PA2015013-13-14 | 3 | 1 | medium | 6 | 0.113 | 0.440 | 0.223 | 0.223 | 201.9 | 0.496 |
| PA2021964-21-22 | 2 | 1 | medium | 4 | 0.123 | 0.385 | 0.218 | 0.218 | 224.7 | 0.668 |
| PA2238640,17+18,#1_9 | 19 | 1 | medium | 4 | 0.252 | 0.620 | 0.379 | 0.379 | 878.8 | 0.348 |
| PA2238640,17+18,#1_9 | 24 | 1 | large | 8 | 0.112 | 0.490 | 0.234 | 0.234 | 1442.0 | 0.416 |
| PA2238640,19+20,#1_10 | 1 | 1 | large | 24 | 0.135 | 0.582 | 0.280 | 0.280 | 1925.2 | 0.496 |

### Common pattern among the five

- All five are `Primary` in the existing label encoding; 3 are Medium and 2 are Large. None is Small.
- Target patch support is not uniformly absent: prior GT support counts are [6, 4, 4, 8, 24].
- Center responses are present but modest: max joint near-target responses range from 0.218 to 0.379.
- 5/5 have max local Classification probability below 0.50; 3/5 have max local Centerness below 0.50.
- 0/5 meet the severe support flag (≤1 valid local Grid cell); 0/5 are within the Train-derived neighboring-TLS separation scale.
- The common signature is therefore weak/low-margin FCOS response plus poor Regression candidate usability, not a clean proof of missing Feature support alone.

## The 79 unresolved GTs

| Metric | Center rescue (n=5) | Unresolved (n=79) |
|---|---:|---:|
| Max cls near median | 0.12306230515241623 | 0.04220453277230263 |
| Max ctr near median | 0.49022048711776733 | 0.4110960066318512 |
| Max joint near median | 0.23395997285842896 | 0.13006658852100372 |
| Valid cells near median | 13.0 | 12.0 |
| Cells joint≥0.20 median | 1.0 | 0.0 |
| Best joint distance median | 878.8192362482743 | 774.5642300127852 |
| Local peak margin median | 0.012215480208396912 | 0.0006859935820102692 |
| Epoch6 raw best IoU median | 0.4958988289943258 | 0.5607635405359983 |

### Unresolved stratification

| Group | Center rescue | Unresolved |
|---|---:|---:|
| Class=1 | 5 | 67 |
| Class=2 | 0 | 12 |
| Size=large | 2 | 45 |
| Size=medium | 3 | 33 |
| Size=small | 0 | 1 |

- The unresolved group has median valid local support `12.0` versus `13.0` for the five rescues, but median max joint response `0.130` versus `0.234`. This weighs against “all unresolved cases are missing support” and toward weak response/spatial contrast.


## Failure-type evidence

| Failure type | Rescue n/5 | Unresolved n/79 | Evidence / implication |
|---|---:|---:|---|
| classification_low | 5 | 74 | Local Classification probability is below the fixed 0.50 diagnostic flag; supports Classification/Center joint training. |
| centerness_low | 3 | 56 | Local Centerness probability is below the fixed 0.50 diagnostic flag; supports improved center supervision. |
| feature_support_low | 0 | 19 | At most one valid local Grid cell; supports dense local sampling or finer spatial support. |
| joint_response_low | 0 | 65 | No local joint response reaches 0.20; the head/FPN representation has no usable signal at the current resolution. |
| response_not_selected_as_peak | 0 | 11 | A usable response exists but no selected Center candidate is nearby; supports peak detection/scale/dedup review. |
| response_not_local_peak | 0 | 9 | The strongest response is not a 3×3 local maximum; supports spatial contrast/peak separation analysis. |
| adjacent_tls_merge_risk | 0 | 10 | Neighboring GT centers fall within the Train-derived separation scale; supports explicit center separation. |
| regression_geometry_risk | 4 | 8 | Usable response exists but Epoch6 raw best IoU is below 0.50; keep Regression optimization in scope. |

## FPN spatial representation assessment

- The cache provides evidence about the current FPN response field, but not a causal proof that unfreezing FPN will help.
- Evidence supporting a spatial-representation problem would be: many unresolved GTs with multiple valid local cells, joint response near/above 0.20, but weak local contrast or no separated local peak.
- Evidence supporting a Classification/Centerness supervision problem would be: valid local support exists but both cls and/or ctr responses remain low.
- Evidence supporting a pure sampling problem would be: unresolved GTs have ≤1 valid local Grid cell.
- Evidence supporting Regression as the dominant remaining issue would be: usable near-target responses exist while raw IoU50 remains poor.

## Recommendation before new module training

1. Do not immediately unfreeze every module. The current five rescues are too few to justify a broad architecture change by themselves.
2. First use this analysis to define the Center Rescue Head target and loss: center heatmap/peak supervision should be evaluated against the unresolved response/support patterns, with explicit adjacent-TLS separation.
3. If unresolved GTs are mostly low-response despite adequate local support, a low-learning-rate joint FPN + Center Rescue Head variable is justified; include a frozen-FPN Center Rescue Head control.
4. If unresolved GTs are mostly support-limited, FPN unfreezing is unlikely to create missing cells; prioritize local dense sampling or higher spatial support instead.
5. Preserve the original FCOS Head and evaluate whether the auxiliary head adds independent GT coverage before connecting ABMIL.

## Visualizations

- `center_rescue_PA2015013-13-14_gt3.png`
- `center_rescue_PA2021964-21-22_gt2.png`
- `center_rescue_PA2238640_17_18_1_9_gt19.png`
- `center_rescue_PA2238640_17_18_1_9_gt24.png`
- `center_rescue_PA2238640_19_20_1_10_gt1.png`
- `unresolved_2020361-21-22_gt2.png`
- `unresolved_2020361-23-24_gt0.png`
- `unresolved_2027278-11-12_gt3.png`
- `unresolved_2027278-11-12_gt9.png`
- `unresolved_PA2015013-13-14_gt1.png`
