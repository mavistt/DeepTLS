# DeepTLS Phase 5 — Official Mask R-CNN smoke

- Status: **PASS_WITH_LIMITATION**
- Constructor: `maskrcnn_resnet50_fpn_v2`; resolved variant: `resnet50_fpn_v2`
- Device: `cuda:0`; weights downloaded: **False**
- Tile: `PA2018767-11-12__x109724__y70770__s1024` (test); TLS targets: 1
- Loss total: `4.062021`; predictions: 10
- Cell Mask R-CNN: **BLOCKED_NOT_FOUND_CELL_GT**

This confirms target compatibility with an official, randomly initialized torchvision Mask R-CNN only. It is not evidence of paper-matched weights, Swin/SENet integration, or reproduction accuracy.
