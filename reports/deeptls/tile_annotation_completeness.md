# Tile annotation completeness audit

Status: **PASS**

Tiles checked: `2877`; expected target rows: `2928`; actual target rows: `2928`.

| check | count |
|---|---:|
| missing tile-instance exposures | 0 |
| extra tile-instance exposures | 0 |
| split inheritance errors | 0 |
| invalid clipped geometries | 0 |

The check compares each tile against every PASS XML polygon on the same WSI using actual polygon clipping.
It does not treat unlabeled tissue as verified negative.
