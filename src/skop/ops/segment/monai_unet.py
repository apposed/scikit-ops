"""Semantic segmentation with a MONAI UNet you trained.

A class per pixel, not an object per label: the output is a class map. No
built-in models -- train one with ``skop.ops.train.train_monai_unet``.

2D or 3D, as the model was trained: ``spatial_dims`` in its .json says which.
A 3D model takes the whole volume, (Z, Y, X); a 2D one a plane.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np

from opspec.op import Axes, op
from opspec.runtime import progress
from opspec.types import ImageOf, LabelsOf


@op(
    env="pytorch",
    # Halo and memory come from the model, so a sizing op reads it; the
    # result is a class map, so tiles are cropped, never blended.
    tile="image",
    sizing="skop.ops._monai:unet_size",
    merge="crop",
)
def monai_unet(
    image: Annotated[ImageOf[np.ndarray], Axes("z?", "y", "x", "c?")],
    model: Path,
    tile_size: Annotated[
        int, {"widget_type": "SpinBox", "min": 64, "max": 4096, "step": 64}
    ] = 1024,
    tile_size_z: Annotated[
        int, {"widget_type": "SpinBox", "min": 8, "max": 1024, "step": 8}
    ] = 64,
    use_tiles: bool = True,
    normalize: bool = True,
    norm_low: float | None = None,
    norm_high: float | None = None,
    norm_clip: bool = True,
    label_background: bool = True,
    use_gpu: bool = True,
) -> LabelsOf[np.ndarray]:
    """Classify every pixel with a trained MONAI UNet.

    Args:
        image: Plane, or volume for a 3D model; grey or RGB. Colour is
            averaged to grey for a model trained on grey.
        model: The ``.pth`` to run. Its .json gives the architecture; an
            older whole pickled network needs none.
        tile_size: Tile edge in Y and X for sliding-window inference.
            Smaller uses less GPU memory.
        tile_size_z: Tile depth in Z, for a 3D model.
        use_tiles: Off runs the whole image at once: faster, more memory.
        normalize: Percentile-normalize (1-99) first, as the training
            patches were.
        norm_low, norm_high: The values that map to 0 and 1, from the whole
            image. Give both when tiling: each tile is then scaled the same.
        norm_clip: Clip normalized values to 0-1.
        label_background: On, background is label 1 and every class has a
            label. Off, background is 0; other classes keep their labels.
        use_gpu: Use the GPU when there is one.

    Returns:
        uint16 class map, the input's shape without colour.
    """
    import torch
    import torch.nn.functional as F
    from monai.inferers import sliding_window_inference

    from .._monai import load_model, prepare

    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    progress(f"Loading MONAI UNet {Path(model).name}")
    net, config = load_model(model, device)
    dims = config["spatial_dims"]
    x = prepare(
        image, config["in_channels"], normalize, dims, norm_low, norm_high, norm_clip
    )
    shape = x.shape[1:]
    t = torch.from_numpy(np.ascontiguousarray(x))[None].to(device)

    # Downsized in Y and X as in training, and the classes sized back afterwards.
    factor = int(config.get("downsize_factor", 1) or 1)
    if factor != 1:
        small = (*shape[:-2], shape[-2] // factor, shape[-1] // factor)
        t = F.interpolate(t, size=small, mode="area")

    progress(f"Running MONAI UNet ({dims}D)")
    with torch.no_grad():
        if use_tiles:
            tile = (tile_size, tile_size)
            if dims == 3:
                tile = (tile_size_z, *tile)
            y = sliding_window_inference(
                t, tile, 1, net, mode="gaussian", overlap=0.125
            )
        else:
            # Each level halves the size, so pad to a multiple of 2**depth.
            stride = 2 ** len(config.get("strides", [2] * 5))
            size = t.shape[2:]
            pad = []
            for n in reversed(size):  # F.pad takes the last axis first
                pad += [0, (-n) % stride]
            y = net(F.pad(t, pad))[(..., *(slice(0, n) for n in size))]

    classes = y.argmax(dim=1, keepdim=True).float()
    if factor != 1:
        classes = F.interpolate(classes, size=shape, mode="nearest")
    classes = classes[0, 0].cpu().numpy().astype(np.uint16)
    # Give the GPU back now: the worker lives on, and on Windows what PyTorch
    # keeps cached is charged to its RAM as well.
    del t, y, net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not config.get("sparse", True):
        # Trained on full labels: 0 was a class. As before this fix.
        return classes + 1 if label_background else classes
    labels = classes + 1  # sparse: the label numbers used in training, 1 is background
    if not label_background:
        labels[labels == 1] = 0  # background hidden; other classes keep theirs
    return labels
