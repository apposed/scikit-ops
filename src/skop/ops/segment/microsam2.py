"""micro_sam 2 automatic instance segmentation: every object, no prompts.

The SAM2 twin of ``skop.ops.segment.microsam``. Its knobs are not micro_sam
1's, hence an op of its own. Two engines, picked by the model:

* A finetuned model (``hvit_*_cells``, ``hvit_s_em_*``) has a decoder, and
  runs micro_sam's "AIS": the decoder predicts foreground and boundaries, and
  the AIS knobs turn those into objects. A knob left as None takes the
  model's tuned default (micro_sam's ``DEFAULT_POSTPROCESSING``).
* A base SAM2 model (``hvit_t/s/b/l``, Meta's weights) has none, and runs
  "AMG": a grid of point prompts, a mask per point, the good ones kept. It
  segments anything object-like, including what the finetuning data left
  unlabelled (e.g. the red blood cells of NeurIPS 2022).

Two sizes set the scale the model sees. SAM2 always looks at 1024 px --
fixed by its weights -- and each tile, halo included, is resized to that.
So *tile_size* and *halo* decide how large objects appear to the model:
512 + 2 x 128 = 768 px, enlarged x1.33, or a whole 2560 px image, shrunk
x0.4. Each run reports the factor.

Shares the 'pytorch' environment (0002), whose micro_sam 2 carries both.
"""

from __future__ import annotations

import contextlib
from enum import Enum
from typing import Annotated

import numpy as np
from opspec.op import Axes, op
from opspec.runtime import progress
from opspec.types import ImageOf, LabelsOf

from .._util import keep_loaded
from .microsam import _ndim

#: Finetuned micro_sam 2 models with a decoder, by what they were trained on.
MODELS = (
    "hvit_t_cells",
    "hvit_s_cells",
    "hvit_b_cells",
    "hvit_l_cells",
    "hvit_s_em_mito",
    "hvit_s_em_nuclei",
)

#: SAM2 itself, no decoder: these run AMG.
BASE_MODELS = ("hvit_t", "hvit_s", "hvit_b", "hvit_l")


class Mode(Enum):
    """How a decoder model's predictions become objects."""

    sparse = "sparse"
    dense = "dense"


#: One predictor and segmenter, for the settings last asked for.
_loaded: dict = {}


def _plane(shape) -> tuple:
    """The in-plane (y, x) size of a YX, YXC or ZYX shape."""
    return tuple(shape[:2]) if _ndim(shape) == 2 else tuple(shape[1:3])


@contextlib.contextmanager
def _global_tile_normalization(image: np.ndarray):
    """Normalize each tile of a 2D *image* by the whole image, not itself.

    micro_sam stretches every tile of a 2D image to the tile's own 2nd and
    98th percentiles, so a tile that is mostly background has its noise
    stretched to full contrast, and objects are found in it. A volume
    already gets whole-volume bounds (``norm_bounds``); for a 2D image there
    is no such setting, so this swaps the tile preparation in
    ``micro_sam.v2.batched_inference`` for the length of the call.
    """
    from micro_sam.util import _ensure_rgb
    from micro_sam.v2 import batched_inference
    from micro_sam.v2.normalization import compute_percentile_bounds, normalize_raw

    bounds = compute_percentile_bounds(_ensure_rgb(image), axis=(0, 1))

    def to_image(tile):
        return normalize_raw(_ensure_rgb(tile), output_dtype="uint8", bounds=bounds)

    original = batched_inference.to_image
    batched_inference.to_image = to_image
    try:
        yield
    finally:
        batched_inference.to_image = original


def _predictor_and_segmenter(model: str, mode: str, **amg):
    def load():
        from micro_sam.v2.automatic_segmentation import (
            get_predictor_and_segmenter,
        )

        progress(f"Loading micro_sam 2 {model} ({mode})")
        return get_predictor_and_segmenter(
            model_type=model, segmentation_mode=mode, **amg
        )

    return keep_loaded(_loaded, (model, mode, tuple(sorted(amg.items()))), load)


@op(env="pytorch")
def microsam2(
    image: Annotated[ImageOf[np.ndarray], Axes("z?", "y", "x", "c?")],
    model: str = "hvit_t_cells",
    mode: Mode = Mode.sparse,
    foreground_threshold: float | None = None,
    density_threshold: float | None = None,
    min_size: int | None = None,
    foreground_weight: float | None = None,
    sigma: float | None = None,
    n_iter: int | None = None,
    dt: float | None = None,
    beta: float | None = None,
    pred_iou_thresh: float = 0.8,
    stability_score_thresh: float = 0.85,
    min_object_size: int = 0,
    max_object_size: int | None = None,
    tiled: bool | None = None,
    tile_size: Annotated[
        int, {"widget_type": "SpinBox", "min": 64, "max": 4096, "step": 32}
    ] = 512,
    halo: Annotated[
        int, {"widget_type": "SpinBox", "min": 0, "max": 512}
    ] = 128,
    global_normalization: bool = False,
) -> LabelsOf[np.ndarray]:
    """Find every object in *image* with micro_sam 2.

    Args:
        image: YX, YXC or ZYX.
        model: A finetuned model (``hvit_t_cells`` ...), run with its decoder,
            or a base SAM2 model (``hvit_b`` ...), run as AMG.
        mode: Decoder models. ``sparse``: seeds, then a watershed, for
            objects with background around them. ``dense``: the watershed
            cuts objects into pieces, then a multicut joins them, for packed,
            touching objects. micro_sam made dense for 3D EM.
        foreground_threshold: Sparse mode. Lower finds more, and fainter,
            objects.
        density_threshold: Decoder models. Seeds need this much flow
            converging on them; lower splits more.
        min_size: Sparse mode. Smallest object kept, in pixels.
        foreground_weight: Sparse mode. How much the foreground map
            counts against the boundary map when splitting touching objects.
        sigma, n_iter, dt: Decoder models. Smoothing, steps and step size of
            the flow tracing that finds the seeds; a watershed then grows
            each seed into an object.
        beta: Dense mode. How readily the multicut joins pieces; lower
            joins more. micro_sam's docstring says the opposite, but on a 2D
            cell image, 0.1 left 323 objects and 0.9 left 1834.
        pred_iou_thresh: Base models. Masks SAM2 scores lower are dropped.
        stability_score_thresh: Base models. Masks that change shape with
            the cut-off are dropped.
        min_object_size, max_object_size: Base models. Object area limits,
            in pixels; None for no upper limit.
        tiled: Split the image into overlapping tiles. None: micro_sam's
            rule (tiles above 768 px) for decoder models, untiled for base
            models, where tile borders cut objects.
        tile_size, halo: Tile edge and overlap on each side, in pixels.
            A tile and its halo are resized to the model's 1024 px, so
            these set the scale objects are seen at.
        global_normalization: Normalize every tile of a 2D image by the
            whole image's 2nd and 98th percentiles. Off is micro_sam's own
            way: each tile by its own, which stretches the noise of a tile
            that is mostly background. A volume is normalized as a whole
            either way.

    Returns:
        A label image shaped like the image's spatial axes.
    """
    from micro_sam.v2.automatic_segmentation import (
        automatic_instance_segmentation,
    )
    from micro_sam.v2.util import DEFAULT_TILING_THRESHOLD

    if model in BASE_MODELS:
        predictor, segmenter = _predictor_and_segmenter(
            model,
            "amg",
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
        )
        knobs = {
            "min_object_size": min_object_size,
            "max_object_size": max_object_size,
        }
    else:
        predictor, segmenter = _predictor_and_segmenter(model, "ais")
        knobs = {
            "mode": mode.value,
            "density_threshold": density_threshold,
            "sigma": sigma,
            "n_iter": n_iter,
            "dt": dt,
        }
        if mode is Mode.dense:
            knobs["beta"] = beta
        else:
            knobs["foreground_threshold"] = foreground_threshold
            knobs["min_size"] = min_size
            knobs["foreground_weight"] = foreground_weight
    plane = _plane(image.shape)
    if tiled is None:
        tiled = model not in BASE_MODELS and max(plane) > DEFAULT_TILING_THRESHOLD
    knobs["tile_shape"] = (tile_size, tile_size) if tiled else (0, 0)
    knobs["halo"] = (halo, halo) if tiled else (0, 0)

    seen = predictor.model.image_size
    if tiled:
        side = tile_size + 2 * halo
        progress(
            f"Tiles of {tile_size} px + {halo} px halo a side = {side} px, "
            f"resized to the model's {seen} px (x{seen / side:.2f})"
        )
    else:
        side = max(plane)
        progress(
            f"Whole image, {side} px, resized to the model's {seen} px "
            f"(x{seen / side:.2f})"
        )

    ndim = _ndim(image.shape)
    normalization = (
        _global_tile_normalization(np.asarray(image))
        if global_normalization and tiled and ndim == 2
        else contextlib.nullcontext()
    )
    progress("Segmenting")
    with normalization:
        labels = automatic_instance_segmentation(
            predictor=predictor,
            segmenter=segmenter,
            input_path=np.asarray(image),
            ndim=ndim,
            verbose=False,
            **{k: v for k, v in knobs.items() if v is not None},
        )
    labels = np.asarray(labels)
    progress(f"Found {len(np.unique(labels)) - 1} objects")
    return labels.astype(np.uint32)
