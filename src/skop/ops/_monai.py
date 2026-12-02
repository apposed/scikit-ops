"""Shared by the MONAI UNet ops: the network, its files, its input.

A model is ``<name>.pth``, a torch state dict, beside ``<name>.json``, the
architecture to build before loading it. Models from napari-ai-lab and its
ancestor are a whole pickled network instead, and load as they are.

Heavy imports stay inside the functions, as in an op module.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from skop.models import MONAI_UNET, monai_unet_config

from ._util import to_gray

#: Percentiles for normalization, as napari-ai-lab's patches use.
PERCENTILES = (1.0, 99.0)


def unet_config(
    in_channels: int,
    out_channels: int,
    depth: int,
    features: int,
    dropout: float,
    spatial_dims: int = 2,
    num_res_units: int = 2,
) -> dict:
    """The architecture, as the .json beside a model records it. Channels
    double per level after the first two, as napari-ai-lab built them."""
    channels = [features * (2 ** (i - 1) if i > 1 else 1) for i in range(depth + 1)]
    return {
        "format": MONAI_UNET,
        "spatial_dims": spatial_dims,
        "in_channels": in_channels,
        "out_channels": out_channels,
        "channels": channels,
        "strides": [2] * depth,
        "num_res_units": num_res_units,
        "dropout": dropout,
    }


def build_unet(config: dict):
    """A fresh network from a config. No activation at the end: the loss and
    the argmax each bring their own."""
    from monai.networks.nets import UNet

    return UNet(
        spatial_dims=config["spatial_dims"],
        in_channels=config["in_channels"],
        out_channels=config["out_channels"],
        channels=tuple(config["channels"]),
        strides=tuple(config["strides"]),
        num_res_units=config["num_res_units"],
        act=("LeakyReLU", {"negative_slope": 0.01, "inplace": True}),
        norm="batch",
        dropout=config["dropout"],
    )


def load_model(path, device):
    """``(net, config)``, in eval mode on *device*. A legacy pickled network
    gets its spatial dims and input channels read off its first convolution."""
    import torch

    config = monai_unet_config(path)
    if config.get("legacy"):
        net = torch.load(path, map_location=device, weights_only=False)
        conv = next(
            m
            for m in net.modules()
            if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d))
        )
        config = {
            **config,
            "spatial_dims": 3 if isinstance(conv, torch.nn.Conv3d) else 2,
            "in_channels": conv.in_channels,
        }
    else:
        net = build_unet(config)
        net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return net.to(device).eval(), config


def save_model(net, config: dict, path) -> None:
    """Weights to *path*, the config to the .json beside it."""
    import torch

    path = Path(path)
    torch.save(net.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps(config, indent=2))


def prepare(image, in_channels: int | None, normalize: bool) -> np.ndarray:
    """A plane as float32 ``(C, Y, X)``. *in_channels* 1 collapses colour,
    3 requires it, None keeps what is there."""
    x = np.asarray(image)
    colour = x.ndim == 3 and x.shape[-1] in (3, 4)
    if x.ndim != 2 and not colour:
        raise ValueError(
            f"Expected a 2D plane, (Y, X) or (Y, X, RGB), got shape {x.shape}. "
            "A volume is segmented slice by slice by the caller."
        )
    if colour:
        x = x[..., :3]
        if in_channels == 1:
            x = to_gray(x)
    elif in_channels not in (None, 1):
        raise ValueError(
            f"This model was trained on {in_channels} channels and the image is grey."
        )

    x = x.astype(np.float32)
    if normalize:
        low, high = np.percentile(x, PERCENTILES)
        if high > low:
            x = np.clip((x - low) / (high - low), 0.0, 1.0)
    # np.percentile's float64 scalars promote x; torch wants float32.
    x = x.astype(np.float32, copy=False)
    return x[None] if x.ndim == 2 else np.moveaxis(x, -1, 0)
