"""Official torchvision Mask R-CNN construction helpers.

This module deliberately exposes an uninitialized official torchvision model.
It does not download weights and does not contain a paper-specific replacement
for the undisclosed DeepTLS implementation.
"""

from __future__ import annotations

from typing import Any


def build_maskrcnn(
    *,
    num_classes: int,
    variant: str = "resnet50_fpn_v2",
    min_size: int = 256,
    max_size: int = 256,
    weights: Any = None,
    weights_backbone: Any = None,
    **kwargs: Any,
):
    """Build an official torchvision Mask R-CNN without pretrained weights.

    ``num_classes`` includes background.  The default DeepTLS TLS target
    therefore uses 3 classes: background, Primary TLS, and Secondary TLS.
    ``variant`` is resolved explicitly and returned with the model so reports
    do not silently claim a paper-specific implementation.
    """

    if num_classes < 2:
        raise ValueError("num_classes must include background and at least one foreground class")
    if min_size <= 0 or max_size <= 0:
        raise ValueError("min_size and max_size must be positive")

    import torchvision.models.detection as detection

    constructors = {
        "resnet50_fpn_v2": "maskrcnn_resnet50_fpn_v2",
        "resnet50_fpn": "maskrcnn_resnet50_fpn",
    }
    try:
        constructor_name = constructors[variant]
    except KeyError as exc:
        raise ValueError(f"unsupported Mask R-CNN variant: {variant}") from exc
    constructor = getattr(detection, constructor_name, None)
    if constructor is None:
        if variant == "resnet50_fpn_v2":
            constructor_name = constructors["resnet50_fpn"]
            constructor = getattr(detection, constructor_name, None)
            resolved_variant = "resnet50_fpn"
        else:
            raise RuntimeError(f"torchvision does not expose {constructor_name}")
    else:
        resolved_variant = variant
    if constructor is None:
        raise RuntimeError("torchvision exposes no supported Mask R-CNN constructor")

    constructor_kwargs = {
        "weights": weights,
        "weights_backbone": weights_backbone,
        "min_size": int(min_size),
        "max_size": int(max_size),
        **kwargs,
    }
    if weights is None:
        constructor_kwargs["num_classes"] = int(num_classes)
        model = constructor(**constructor_kwargs)
    else:
        # torchvision's COCO enum fixes the constructor to 91 categories. Load
        # that official checkpoint first, then replace only the task-specific
        # box/mask predictors with randomly initialized 3-class heads.
        model = constructor(**constructor_kwargs)
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

        box_in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(box_in_features, int(num_classes))
        mask_in_channels = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_in_channels, 256, int(num_classes))
    return model, resolved_variant, constructor_name

