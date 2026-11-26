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

    model = constructor(
        weights=None,
        weights_backbone=None,
        num_classes=int(num_classes),
        min_size=int(min_size),
        max_size=int(max_size),
        **kwargs,
    )
    return model, resolved_variant, constructor_name

