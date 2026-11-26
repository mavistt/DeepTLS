# DeepTLS tile / model-input resolution analysis

Status: **PASS_WITH_LIMITATION**

## Original TLS geometry (level-0 pixels)

| quantity | P10 | P25 | Median | P75 | P90 |
|---|---:|---:|---:|---:|---:|
| width | 979.00 | 1324.00 | 2097.50 | 3645.75 | 5635.30 |
| height | 948.70 | 1324.75 | 2049.50 | 3514.75 | 5408.00 |
| shortest_side | 832.00 | 1123.25 | 1735.50 | 2947.50 | 4524.30 |
| polygon_area | 635557.95 | 1119193.38 | 2560091.00 | 7339178.25 | 17302586.45 |
| bbox_area | 1034864.80 | 1805997.00 | 4258149.50 | 12277098.00 | 28452234.80 |

## Candidate combinations

| tile | input | whole bbox | effective shortest P10 | P25 | median | P10≥16 | P10≥24 |
|---:|---:|---:|---:|---:|---:|:---:|:---:|
| 1024 | 512 | 0.0483 | 416.00 | 561.62 | 867.75 | True | True |
| 1024 | 768 | 0.0483 | 624.00 | 842.44 | 1301.62 | True | True |
| 1024 | 1024 | 0.0483 | 832.00 | 1123.25 | 1735.50 | True | True |
| 1024 | 1280 | 0.0483 | 1040.00 | 1404.06 | 2169.38 | True | True |
| 2048 | 512 | 0.3954 | 208.00 | 280.81 | 433.88 | True | True |
| 2048 | 768 | 0.3954 | 312.00 | 421.22 | 650.81 | True | True |
| 2048 | 1024 | 0.3954 | 416.00 | 561.62 | 867.75 | True | True |
| 2048 | 1280 | 0.3954 | 520.00 | 702.03 | 1084.69 | True | True |
| 4096 | 512 | 0.7394 | 104.00 | 140.41 | 216.94 | True | True |
| 4096 | 768 | 0.7394 | 156.00 | 210.61 | 325.41 | True | True |
| 4096 | 1024 | 0.7394 | 208.00 | 280.81 | 433.88 | True | True |
| 4096 | 1280 | 0.7394 | 260.00 | 351.02 | 542.34 | True | True |
| 8192 | 512 | 0.9562 | 52.00 | 70.20 | 108.47 | True | True |
| 8192 | 768 | 0.9562 | 78.00 | 105.30 | 162.70 | True | True |
| 8192 | 1024 | 0.9562 | 104.00 | 140.41 | 216.94 | True | True |
| 8192 | 1280 | 0.9562 | 130.00 | 175.51 | 271.17 | True | True |

## Physical-scale metadata

Checked WSI: 281; unknown counts: `{'openslide.mpp-x': 5, 'openslide.mpp-y': 5, 'openslide.objective-power': 5, 'aperio.MPP': 145, 'aperio.AppMag': 145}`.
Unknown values are not imputed.
