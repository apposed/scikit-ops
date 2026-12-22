"""Helpers shared between ops.

Kept as light as an op module, since it is imported alongside them during
discovery.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum

import numpy as np


class Footprint(Enum):
    """Shape of a structuring element, as the metric its radius measures in.

    ``ball`` is Euclidean and the usual choice: it is isotropic, so an
    operation does not depend on how the object happens to be oriented.
    ``box`` is Chebyshev and the fastest, at the cost of favouring the
    diagonals. ``diamond`` is Manhattan, the tightest of the three.
    """

    ball = "ball"
    box = "box"
    diamond = "diamond"


def footprint(ndim: int, radius: int, shape: Footprint = Footprint.ball) -> np.ndarray:
    """A structuring element of the given radius, in the given dimension.

    Generated rather than taken from ``skimage.morphology``, whose generators
    are one function per dimension -- ``disk`` for 2-D, ``ball`` for 3-D and
    nothing beyond. The three shapes are the three usual metrics, so each is a
    distance from the centre thresholded at ``radius``.
    """
    grid = np.indices((2 * radius + 1,) * ndim) - radius
    if shape is Footprint.ball:
        distance = np.sqrt((grid.astype(np.float64) ** 2).sum(axis=0))
    elif shape is Footprint.box:
        distance = np.abs(grid).max(axis=0)
    else:
        distance = np.abs(grid).sum(axis=0)
    return (distance <= radius).astype(np.uint8)


def channel_axis(image: np.ndarray) -> int | None:
    """``-1`` when a trailing axis looks like RGB(A), else ``None``.

    The same guess :func:`to_gray` makes, for ops that keep the channels
    rather than collapsing them.
    """
    if image.ndim >= 3 and image.shape[-1] in (3, 4):
        return -1
    return None


def per_channel(
    image: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Apply a spatial filter to each RGB(A) channel, or to the whole array.

    A neighborhood is a spatial notion, and mixing red into green is never
    what a filter meant. Arrays without a trailing channel axis go through
    untouched, so an op needs no branch of its own.
    """
    if channel_axis(image) is None:
        return fn(image)
    return np.stack(
        [fn(image[..., c]) for c in range(image.shape[-1])],
        axis=-1,
    )


def to_gray(image: np.ndarray) -> np.ndarray:
    """Collapse a small trailing channel axis, leaving other axes alone.

    A trailing extent of 3 or 4 is taken to be RGB(A); anything else is
    assumed to be spatial and returned untouched.
    """
    if image.ndim >= 3 and image.shape[-1] in (3, 4):
        return image[..., :3].mean(axis=-1)
    return image


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Promote an image to the ``(H, W, 3)`` uint8 an RGB model expects.

    The other direction from :func:`to_gray`, and the thing every detector
    ported from natural-image work needs: a 16-bit microscopy plane means
    nothing to a model trained on photographs until it is contrast-stretched
    into 8-bit and given three channels.

    Percentile-stretched rather than min-max scaled, so a single hot pixel
    cannot flatten everything else to black. Already-uint8 RGB is returned
    untouched, since that is exactly what the model wants.
    """
    if image.ndim == 3 and image.shape[-1] == 4:
        image = image[..., :3]
    if image.ndim == 3 and image.shape[-1] == 3 and image.dtype == np.uint8:
        return image
    if image.ndim > 2 and not (image.ndim == 3 and image.shape[-1] == 3):
        raise ValueError(f"expected a 2-D image or (H, W, 3), got shape {image.shape}")

    x = image.astype(np.float32)
    low, high = np.percentile(x, (1.0, 99.8))
    if high <= low:
        # A blank or single-valued image: stretching it would divide by zero.
        high = low + 1.0
    x = np.clip((x - low) / (high - low), 0.0, 1.0)
    x = (x * 255).astype(np.uint8)

    if x.ndim == 2:
        x = np.repeat(x[:, :, None], 3, axis=2)
    return np.ascontiguousarray(x)


def take_only_what_is_needed() -> None:
    """Ask TensorFlow for the memory it uses, not for the whole card.

    By default TF claims almost all free VRAM the first time it touches the
    GPU. That is fine for a process that owns the machine and wrong for one
    of several -- a napari session holding torch models, a second worker, or
    just this op called twice. The symptom is a RESOURCE_EXHAUSTED failure
    while nvidia-smi shows most of the memory held by a process that is not
    using it.

    Must run before any GPU work; TensorFlow refuses to change this once the
    device is initialised, which is why the failure is ignored rather than
    raised.
    """
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:  # already initialised; nothing to be done here
            pass


#: Every slot keep_loaded has filled, so release_kept_models can empty them.
_slots: list[dict] = []


def keep_loaded(slot: dict, key: object, load: Callable[[], object]) -> object:
    """One model per op, kept loaded between calls (design 0019).

    *slot* is the op module's own dict. The model *load* builds is kept and
    handed back while calls ask for the same *key*, and replaced when one asks
    for another -- so a run of predicts loads once, and switching models costs
    what it always did. Put in the key everything the model depends on,
    including :func:`modified` for one read from disk.
    :func:`release_kept_models` empties every slot.
    """
    if not any(known is slot for known in _slots):
        _slots.append(slot)
    if "model" not in slot or slot.get("key") != key:
        slot.clear()
        slot["model"] = load()
        slot["key"] = key
    return slot["model"]


def release_kept_models() -> int:
    """Drops every model :func:`keep_loaded` is keeping; how many it dropped.

    A runner's release calls this before it empties the GPU caches, since a
    kept model is still referred to and would otherwise stay. Its memory goes
    back once nothing else refers to it: torch's when its cache is emptied,
    TensorFlow's only when the worker stops (design 0019).
    """
    dropped = sum(1 for slot in _slots if "model" in slot)
    for slot in _slots:
        slot.clear()
    return dropped


def modified(path) -> float | None:
    """When the model at *path* last changed, for :func:`keep_loaded`'s key.

    A file's modification time; a directory's newest file's. None for a name
    that is not a path, such as a built-in model. Retraining into the same
    place changes it, so the kept model is not answered for stale weights.
    """
    import os

    if path is None or not os.path.exists(str(path)):
        return None
    if os.path.isdir(str(path)):
        times = [os.path.getmtime(os.path.join(str(path), f)) for f in os.listdir(str(path))]
        return max(times, default=None)
    return os.path.getmtime(str(path))
