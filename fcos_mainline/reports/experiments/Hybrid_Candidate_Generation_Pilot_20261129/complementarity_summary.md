# FCOS / Center Complementarity Analysis

Fixed threshold: 0.20. Matching and one-to-one center-hit rules are inherited from the completed Center-based pilot. GT is used only for this evaluation table, never for candidate generation.

| Category | Count | Fraction of 549 GT |
|---|---:|---:|
| both | 430 | 0.7832 |
| epoch6_only | 35 | 0.0638 |
| center_only | 5 | 0.0091 |
| neither | 79 | 0.1439 |

## Center rescue

- Center-based independently finds `5` GT that Epoch 6 FCOS misses under the same Center Hit rule.
- Epoch 6 independently finds `35` GT that Center-based misses.
- Both miss `79` GT; these are the unresolved target pool for later diagnosis.

### Class

| Group | Both | Epoch6 only | Center only | Neither |
|---|---:|---:|---:|---:|
| 1 | 315 | 24 | 5 | 67 |
| 2 | 115 | 11 | 0 | 12 |

### Size

| Group | Both | Epoch6 only | Center only | Neither |
|---|---:|---:|---:|---:|
| large | 322 | 27 | 2 | 45 |
| medium | 107 | 8 | 3 | 33 |
| small | 1 | 0 | 0 | 1 |

### Target patch support

| Group | Both | Epoch6 only | Center only | Neither |
|---|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 19 |
| 1 | 1 | 0 | 0 | 1 |
| 10 | 14 | 1 | 0 | 0 |
| 102 | 1 | 0 | 0 | 0 |
| 104 | 0 | 1 | 0 | 0 |
| 11 | 4 | 0 | 0 | 0 |
| 114 | 0 | 1 | 0 | 0 |
| 12 | 43 | 1 | 0 | 2 |
| 126 | 0 | 1 | 0 | 0 |
| 13 | 1 | 0 | 0 | 0 |
| 14 | 1 | 0 | 0 | 1 |
| 145 | 0 | 0 | 0 | 1 |
| 15 | 18 | 1 | 0 | 2 |
| 152 | 1 | 0 | 0 | 0 |
| 16 | 22 | 0 | 0 | 2 |
| 17 | 0 | 0 | 0 | 1 |
| 175 | 0 | 1 | 0 | 0 |
| 18 | 5 | 1 | 0 | 0 |
| 19 | 4 | 0 | 0 | 0 |
| 2 | 16 | 0 | 0 | 10 |
| 20 | 17 | 0 | 0 | 1 |
| 21 | 1 | 2 | 0 | 0 |
| 22 | 2 | 0 | 0 | 0 |
| 23 | 3 | 0 | 0 | 0 |
| 24 | 14 | 1 | 1 | 0 |
| 25 | 10 | 0 | 0 | 0 |
| 27 | 3 | 2 | 0 | 0 |
| 28 | 4 | 0 | 0 | 0 |
| 29 | 1 | 0 | 0 | 0 |
| 3 | 12 | 1 | 0 | 2 |
| 30 | 11 | 0 | 0 | 1 |
| 32 | 6 | 1 | 0 | 2 |
| 34 | 1 | 0 | 0 | 0 |
| 342 | 0 | 0 | 0 | 1 |
| 35 | 10 | 0 | 0 | 2 |
| 36 | 4 | 0 | 0 | 1 |
| 37 | 1 | 0 | 0 | 0 |
| 38 | 1 | 0 | 0 | 0 |
| 39 | 1 | 1 | 0 | 0 |
| 4 | 44 | 6 | 2 | 5 |
| 40 | 4 | 1 | 0 | 1 |
| 42 | 3 | 0 | 0 | 0 |
| 43 | 0 | 0 | 0 | 1 |
| 45 | 0 | 1 | 0 | 0 |
| 48 | 2 | 0 | 0 | 0 |
| 49 | 2 | 0 | 0 | 0 |
| 5 | 3 | 1 | 0 | 2 |
| 50 | 1 | 0 | 0 | 0 |
| 53 | 0 | 1 | 0 | 0 |
| 54 | 3 | 0 | 0 | 0 |
| 56 | 2 | 0 | 0 | 0 |
| 59 | 1 | 0 | 0 | 0 |
| 6 | 51 | 5 | 1 | 15 |
| 60 | 3 | 0 | 0 | 1 |
| 63 | 1 | 0 | 0 | 0 |
| 64 | 1 | 0 | 0 | 0 |
| 69 | 1 | 0 | 0 | 0 |
| 7 | 4 | 0 | 0 | 1 |
| 70 | 0 | 1 | 0 | 1 |
| 72 | 3 | 1 | 0 | 0 |
| 78 | 1 | 1 | 0 | 0 |
| 8 | 37 | 0 | 1 | 1 |
| 80 | 0 | 1 | 0 | 0 |
| 9 | 30 | 0 | 0 | 2 |

## Decision gate

Center rescue count = `5`. The Hybrid stage is continued because Center provides independent GT coverage.
