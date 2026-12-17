"""Semantic segmentation with a MONAI UNet you trained.

A class per pixel, not an object per label: the output is a class map. No
built-in models -- train one with ``skop.ops.train.train_monai_unet``.

2D models only for now. ``spatial_dims`` is in every model's .json, so a 3D
model is refused by name rather than mistaken for a 2D one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np

from opspec.op import Axes, op
from opspec.runtime import progress
from opspec.types import ImageOf, LabelsOf


@op(env="pytorch")
def monai_unet(
    image: Annotated[ImageOf[np.ndarray], Axes("y", "x", "c?")],
    model: Path,
    tile_size: Annotated[
        int, {"widget_type": "SpinBox", "min": 64, "max": 4096, "step": 64}
    ] = 1024,
    use_tiles: bool = True,
    normalize: bool = True,
    label_background: bool = True,
    use_gpu: bool = True,
) -> LabelsOf[np.ndarray]:
    """Classify every pixel with a trained MONAI UNet.

    Args:
        image: Plane to segment, grey or RGB. Colour is averaged to grey
            for a model trained on grey.
        model: The ``.pth`` to run. Its .json gives the architecture; an
            older whole pickled network needs none.
        tile_size: Tile edge for sliding-window inference. Smaller uses less
            GPU memory.
        use_tiles: Off runs the whole image at once: faster, more memory.
        normalize: Percentile-normalize (1-99) first, as the training
            patches were.
        label_background: On, background is label 1 and every class has a
            label. Off, background is 0; other classes keep their labels.
        use_gpu: Use the GPU when there is one.

    Returns:
        uint16 class map, the input's height and width.
    """
    import torch
    import torch.nn.functional as F
    from monai.inferers import sliding_window_inference

    from .._monai import load_model, prepare

    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    progress(f"Loading MONAI UNet {Path(model).name}")
    net, config = load_model(model, device)
    if config["spatial_dims"] != 2:
        raise ValueError(
            f"{Path(model).name} is a {config['spatial_dims']}D model; this op "
            "runs 2D ones."
        )

    x = prepare(image, config["in_channels"], normalize)
    height, width = x.shape[1:]
    t = torch.from_numpy(np.ascontiguousarray(x))[None].to(device)

    # Downsized as in training, and the classes sized back afterwards.
    factor = int(config.get("downsize_factor", 1) or 1)
    if factor != 1:
        t = F.interpolate(t, size=(height // factor, width // factor), mode="area")

    progress("Running MONAI UNet")
    with torch.no_grad():
        if use_tiles:
            y = sliding_window_inference(
                t, (tile_size, tile_size), 1, net, mode="gaussian", overlap=0.125
            )
        else:
            # Each level halves the size, so pad to a multiple of 2**depth.
            stride = 2 ** len(config.get("strides", [2] * 5))
            h, w = t.shape[-2:]
            t = F.pad(t, (0, (-w) % stride, 0, (-h) % stride))
            y = net(t)[..., :h, :w]

    classes = y.argmax(dim=1, keepdim=True).float()
    if factor != 1:
        classes = F.interpolate(classes, size=(height, width), mode="nearest")
    classes = classes[0, 0].cpu().numpy().astype(np.uint16)
    if not config.get("sparse", True):
        # Trained on full labels: 0 was a class. As before this fix.
        return classes + 1 if label_background else classes
    labels = classes + 1  # sparse: the label numbers used in training, 1 is background
    if not label_background:
        labels[labels == 1] = 0  # background hidden; other classes keep theirs
    return labels
