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

from opspec.op import op
from skop.models import MONAI_UNET, monai_unet_config

from ._util import to_gray

#: Percentiles for normalization, as napari-ai-lab's patches use.
PERCENTILES = (1.0, 99.0)

#: GPU memory PyTorch reserves per byte it uses, measured on a 3D UNet.
RESERVED = 1.5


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


def prepare(
    image,
    in_channels: int | None,
    normalize: bool,
    spatial_dims: int = 2,
    low: float | None = None,
    high: float | None = None,
    clip: bool = True,
) -> np.ndarray:
    """A plane or volume as float32 ``(C, [Z,] Y, X)``. *in_channels* 1
    collapses colour, 3 requires it, None keeps what is there. *low*, *high*:
    the whole image's percentiles, so every tile is scaled the same."""
    x = np.asarray(image)
    colour = x.ndim == spatial_dims + 1 and x.shape[-1] in (3, 4)
    if x.ndim != spatial_dims and not colour:
        shape = "(Y, X)" if spatial_dims == 2 else "(Z, Y, X)"
        raise ValueError(
            f"Expected {shape}, or with RGB last, for a {spatial_dims}D "
            f"model; got shape {x.shape}."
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
        if low is None or high is None:
            low, high = np.percentile(x, PERCENTILES)
        if high > low:
            x = (x - low) / (high - low)
            if clip:
                x = np.clip(x, 0.0, 1.0)
    # np.percentile's float64 scalars promote x; torch wants float32.
    x = x.astype(np.float32, copy=False)
    return x[None] if x.ndim == spatial_dims else np.moveaxis(x, -1, 0)


@op(env="pytorch")
def unet_size(
    model: Path,
    tile_size: int = 1024,
    tile_size_z: int = 64,
    use_tiles: bool = True,
    use_gpu: bool = True,
) -> dict:
    """Overlap and memory for ``segment.monai_unet``, from the network itself.

    The runner calls this before planning tiles (``@op(sizing=...)``). Layer
    outputs come from a pass on torch's meta device: shapes only, no data.
    Every layer's output is counted at once, so it errs high.
    """
    import math

    import torch

    net, config = load_model(model, "cpu")
    dims = config["spatial_dims"]
    weights = sum(p.numel() * p.element_size() for p in net.parameters())

    convs = (
        torch.nn.Conv2d,
        torch.nn.Conv3d,
        torch.nn.ConvTranspose2d,
        torch.nn.ConvTranspose3d,
    )
    sizes = []
    for m in net.modules():
        if isinstance(m, convs):
            m.register_forward_hook(lambda _m, _i, out: sizes.append(out.numel()))
    side = 64  # a multiple of 2**depth for depth up to 6
    x = torch.empty((1, config["in_channels"], *[side] * dims), device="meta")
    with torch.no_grad():
        classes = net.to("meta")(x).shape[1]
    layers = 4 * sum(sizes) / side**dims  # float32 bytes per input voxel

    # The whole tile stays in memory: input, one score map per class, MONAI's
    # weight map and the argmax. All float32.
    buffers = 4 * (config["in_channels"] + classes + 2)
    if use_tiles:
        window = tile_size**2 * (tile_size_z if dims == 3 else 1)
        bytes_per_voxel, fixed = buffers, weights + layers * window
    else:
        bytes_per_voxel, fixed = buffers + layers, weights
    gpu = use_gpu and torch.cuda.is_available()
    if gpu:
        # PyTorch reserves more than it uses: its cache keeps freed blocks.
        # Measured 23.3 GB reserved for 15.2 GB used (spec model-sized-tiling).
        fixed *= RESERVED
        # The worker's own copies, in RAM: input twice, float classes, and the
        # uint16 result twice. Planning sees one device; take the larger.
        bytes_per_voxel = max(bytes_per_voxel, 4 + 4 + 4 + 2 + 2)
    # The UNet sees far past a voxel: 1/8 of tile_size on every axis, Z too.
    # 8 in Z (1/8 of tile_size_z) left seams (spec model-sized-tiling).
    halo = math.ceil(tile_size / 8)
    return {
        "halo": halo,
        # More means memory is too low: 1024 tiles took ~40 min, 16 took 81 s.
        "max_tiles": 64,
        "advice": "Lower tile_size or tile_size_z, or close other programs.",
        "bytes_per_voxel": math.ceil(bytes_per_voxel),
        "fixed": int(fixed),
        "device": "gpu" if gpu else "cpu",
    }
