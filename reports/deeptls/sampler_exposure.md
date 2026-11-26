# DeepTLS train-only sampler exposure

Status: **PASS_WITH_LIMITATION**

Split: `train`; tile pool: `2047`; simulated samples: `2047`.

| mode | unique WSI | sampled tiles | unique tiles | unique instances | primary exposures | secondary exposures | secondary fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Natural | 195 | 2047 | 2047 | 2048 | 1583 | 504 | 0.2415 |
| Balanced-40 | 187 | 2047 | 1240 | 1254 | 1271 | 853 | 0.4016 |
| Balanced-50 | 188 | 2047 | 1164 | 1174 | 1060 | 1070 | 0.5023 |

The sampler is exposure-aware: every selected tile contributes all known target instances in that tile.
It does not infer verified negatives from unlabeled areas.
