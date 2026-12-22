"""StarDist 2D inference, pretrained or from a model on disk.

Ported from src/imgops/implementations/stardist2d.py. Shares the
'stardist-tf' environment with starfun3d.py.

Two ops for the pretrained models rather than one with a ``model`` switch,
because they do not accept the same thing: the H&E model is trained on stain
colour and always wants a channel axis, while the fluorescence model wants a
single channel and collapses one if it is given it. That is a difference in
what the op *consumes*, so it belongs in ``Axes`` where a front end can see
it, not in an enum parameter where it is invisible until StarDist raises.

``stardist2d_custom`` is the third, and takes a directory. It cannot make the
same declaration -- a model on disk is single- or multi-channel depending on
how it was trained -- so it declares ``c?`` and reads the model's own
``config.json`` to decide. A caller with many trained models points this one
op at each of them in turn; see design 0011.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np

from opspec.op import Axes, op
from opspec.runtime import progress
from opspec.types import ImageOf, LabelsOf

from .._util import keep_loaded, modified, take_only_what_is_needed, to_gray

_FLUO = "2D_versatile_fluo"
_HE = "2D_versatile_he"
# Larger input aborts StarDist's NMS from about 1e19; see _run.
_MAX_INPUT = 1e12
# The edge, in pixels, tiles=0 keeps each tile near: small enough that a
# whole photo fits a laptop GPU. TensorFlow keeps its peak for good, so the
# peak is what the rest of the session has to live with.
_TILE = 1024
#: The model last asked for, kept loaded for the next call; see keep_loaded.
_loaded: dict = {}


@op(env="stardist-tf")
def stardist2d_fluo(
    image: Annotated[ImageOf[np.ndarray], Axes("y", "x", "c?")],
    prob_thresh: Annotated[
        float,
        {"widget_type": "FloatSlider", "min": 0.0, "max": 1.0, "step": 0.05},
    ] = 0.5,
    nms_thresh: Annotated[
        float,
        {"widget_type": "FloatSlider", "min": 0.0, "max": 1.0, "step": 0.05},
    ] = 0.4,
    normalize: bool = True,
    pmin: Annotated[
        float,
        {"widget_type": "FloatSpinBox", "min": 0.0, "max": 100.0, "step": 0.1},
    ] = 1.0,
    pmax: Annotated[
        float,
        {"widget_type": "FloatSpinBox", "min": 0.0, "max": 100.0, "step": 0.1},
    ] = 99.8,
    tiles: Annotated[int, {"widget_type": "SpinBox", "min": 0, "max": 64}] = 0,
) -> LabelsOf[np.ndarray]:
    """Detect objects in a fluorescence image with pretrained StarDist.

    Args:
        image: Plane to segment. A trailing RGB(A) axis is collapsed, since
            this model wants a single channel.
        prob_thresh: Object probability threshold.
        nms_thresh: Non-maximum suppression threshold.
        normalize: Whether to percentile-normalize the input first.
        pmin: Percentile mapped to 0 when normalizing.
        pmax: Percentile mapped to 1 when normalizing. If the two land on
            the same value -- a mostly empty image -- min and max are used.
        tiles: Tiles per side to predict in, which StarDist stitches back
            together; this bounds GPU memory. 0 picks enough to keep each
            tile near 1024 px.

    Returns:
        A label image, one integer per detected object.

    Note: the model weights are downloaded on first use.
    """
    return _predict(
        to_gray(image), _FLUO, prob_thresh, nms_thresh, normalize, pmin, pmax,
        tiles,
    )


@op(env="stardist-tf")
def stardist2d_he(
    image: Annotated[ImageOf[np.ndarray], Axes("y", "x", "c")],
    prob_thresh: Annotated[
        float,
        {"widget_type": "FloatSlider", "min": 0.0, "max": 1.0, "step": 0.05},
    ] = 0.5,
    nms_thresh: Annotated[
        float,
        {"widget_type": "FloatSlider", "min": 0.0, "max": 1.0, "step": 0.05},
    ] = 0.4,
    normalize: bool = True,
    pmin: Annotated[
        float,
        {"widget_type": "FloatSpinBox", "min": 0.0, "max": 100.0, "step": 0.1},
    ] = 1.0,
    pmax: Annotated[
        float,
        {"widget_type": "FloatSpinBox", "min": 0.0, "max": 100.0, "step": 0.1},
    ] = 99.8,
    tiles: Annotated[int, {"widget_type": "SpinBox", "min": 0, "max": 64}] = 0,
) -> LabelsOf[np.ndarray]:
    """Detect objects in an H&E-stained image with pretrained StarDist.

    Args:
        image: Plane to segment, with its colour channels intact -- this model
            is trained on stain colour, so the channel axis is required.
        prob_thresh: Object probability threshold.
        nms_thresh: Non-maximum suppression threshold.
        normalize: Whether to percentile-normalize the input first.
        pmin: Percentile mapped to 0 when normalizing.
        pmax: Percentile mapped to 1 when normalizing. If the two land on
            the same value -- a mostly empty image -- min and max are used.
        tiles: Tiles per side to predict in, which StarDist stitches back
            together; this bounds GPU memory. 0 picks enough to keep each
            tile near 1024 px.

    Returns:
        A label image, one integer per detected object.

    Note: the model weights are downloaded on first use.
    """
    return _predict(
        image, _HE, prob_thresh, nms_thresh, normalize, pmin, pmax, tiles
    )


@op(env="stardist-tf")
def stardist2d_custom(
    image: Annotated[ImageOf[np.ndarray], Axes("y", "x", "c?")],
    model_dir: Annotated[str, {"widget_type": "FileEdit", "mode": "d"}] = "",
    prob_thresh: Annotated[
        float,
        {"widget_type": "FloatSlider", "min": 0.0, "max": 1.0, "step": 0.05},
    ] = 0.5,
    nms_thresh: Annotated[
        float,
        {"widget_type": "FloatSlider", "min": 0.0, "max": 1.0, "step": 0.05},
    ] = 0.4,
    normalize: bool = True,
    pmin: Annotated[
        float,
        {"widget_type": "FloatSpinBox", "min": 0.0, "max": 100.0, "step": 0.1},
    ] = 1.0,
    pmax: Annotated[
        float,
        {"widget_type": "FloatSpinBox", "min": 0.0, "max": 100.0, "step": 0.1},
    ] = 99.8,
    tiles: Annotated[int, {"widget_type": "SpinBox", "min": 0, "max": 64}] = 0,
) -> LabelsOf[np.ndarray]:
    """Detect objects with a StarDist 2D model loaded from disk.

    The counterpart to the two pretrained ops: same prediction, but the model
    comes from a directory rather than StarDist's download cache. That is what
    a model trained by ``skop.ops.train`` -- or by anything else that writes a
    StarDist model -- is loaded with.

    Args:
        image: Plane to segment. The trailing channel axis is collapsed when
            the model expects a single channel, and kept when it does not;
            the model's own config decides, not the caller.
        model_dir: Directory holding ``config.json`` and the weights. The
            directory name is the model name, as StarDist stores it.
        prob_thresh: Object probability threshold.
        nms_thresh: Non-maximum suppression threshold.
        normalize: Whether to percentile-normalize the input first.
        pmin: Percentile mapped to 0 when normalizing.
        pmax: Percentile mapped to 1 when normalizing. If the two land on
            the same value -- a mostly empty image -- min and max are used.
        tiles: Tiles per side to predict in, which StarDist stitches back
            together; this bounds GPU memory. 0 picks enough to keep each
            tile near 1024 px.

    Returns:
        A label image, one integer per detected object.
    """
    import json
    import os

    take_only_what_is_needed()
    from stardist.models import StarDist2D

    if not model_dir:
        raise ValueError(
            "model_dir is required -- this op loads a model from disk. Use "
            "stardist2d_fluo or stardist2d_he for the pretrained models."
        )

    model_dir = os.path.normpath(model_dir)
    basedir, name = os.path.split(model_dir)
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        raise ValueError(f"No StarDist model in {model_dir}: no config.json")

    with open(config_path) as f:
        n_channel_in = json.load(f).get("n_channel_in", 1)

    x = image if n_channel_in > 1 else to_gray(image)

    def load():
        progress(f"Loading model {name}")
        return StarDist2D(None, name=name, basedir=basedir)

    net = keep_loaded(_loaded, (model_dir, modified(model_dir)), load)

    return _run(net, x, prob_thresh, nms_thresh, normalize, pmin, pmax, tiles)


def _predict(
    x: np.ndarray,
    model: str,
    prob_thresh: float,
    nms_thresh: float,
    normalize: bool,
    pmin: float,
    pmax: float,
    tiles: int = 0,
) -> np.ndarray:
    """Run one pretrained StarDist 2D model over an already-shaped array."""
    take_only_what_is_needed()
    from stardist.models import StarDist2D

    def load():
        progress(f"Loading pretrained model {model}")
        return StarDist2D.from_pretrained(model)

    net = keep_loaded(_loaded, (model,), load)
    return _run(net, x, prob_thresh, nms_thresh, normalize, pmin, pmax, tiles)


def _normalize(x: np.ndarray, pmin: float, pmax: float) -> np.ndarray | None:
    """Map percentiles *pmin* and *pmax* to 0 and 1, as csbdeep does.

    Returns None for a blank image, which has no range to map.

    csbdeep's own ``normalize`` divides by ``hi - lo + 1e-20``. That keeps a
    blank image finite, but not a sparse one: when most pixels are 0, both
    percentiles are 0 while a few pixels are not, and those land near 1e22.
    The network turns that into nonsense distances, and StarDist's compiled
    NMS then aborts the process -- no exception, just a dead worker. So a
    collapsed range falls back to min and max, and says so.
    """
    if not 0.0 <= pmin < pmax <= 100.0:
        raise ValueError(f"need 0 <= pmin < pmax <= 100, got pmin={pmin}, pmax={pmax}")

    x = np.asarray(x, dtype=np.float32)
    lo, hi = (float(v) for v in np.percentile(x, [pmin, pmax]))
    if hi <= lo:
        lo, hi = float(x.min()), float(x.max())
        if hi <= lo:
            return None
        progress(
            f"Percentiles {pmin:g} and {pmax:g} are both {lo:g} -- the image is "
            "mostly one value. Normalizing by min and max instead; raise pmax "
            "or lower pmin to choose the range yourself."
        )
    return (x - lo) / (hi - lo)


def _run(
    net,
    x: np.ndarray,
    prob_thresh: float,
    nms_thresh: float,
    normalize: bool,
    pmin: float = 1.0,
    pmax: float = 99.8,
    tiles: int = 0,
) -> np.ndarray:
    """Normalize if asked, then predict instances with an already-loaded net."""
    # Labels are per pixel, so a trailing channel axis is not part of them.
    blank = np.zeros(np.shape(x)[:2], dtype=np.uint16)

    if normalize:
        x = _normalize(x, pmin, pmax)
        if x is None:
            progress("The image is blank: nothing to segment")
            return blank

    # Checked here because StarDist does not: either of these reaches its
    # compiled NMS, which aborts the whole worker instead of raising.
    if not np.isfinite(x).all():
        raise ValueError(
            "The image has nan or inf values, which StarDist cannot segment."
        )
    # The predicted ray lengths scale with the input -- about 3.5x its
    # maximum -- and NMS aborts once their squares overflow float32, from
    # around 1e19 in. Input that large comes from normalizing an image whose
    # percentiles collapsed (csbdeep's divide by 1e-20), e.g. with this op's
    # normalize off and the image normalized beforehand. The limit is well
    # below the crash and far above anything StarDist could segment: past
    # about 1e10 the result is already noise.
    peak = float(np.abs(x).max())
    if peak > _MAX_INPUT:
        raise ValueError(
            f"The image has values up to {peak:.3g}; StarDist expects roughly "
            "0 to 1. If it was normalized beforehand, its low and high "
            "percentiles were probably equal -- a mostly empty image -- so "
            "turn on this op's normalize, which handles that."
        )

    # One count per spatial axis; a channel axis is never split.
    n = tiles or max(1, -(-max(np.shape(x)[:2]) // _TILE))
    n_tiles = (n, n) + (1,) * (np.ndim(x) - 2)
    progress(f"Predicting instances in {n} x {n} tiles")
    labels, _ = net.predict_instances(
        x,
        prob_thresh=prob_thresh,
        nms_thresh=nms_thresh,
        n_tiles=n_tiles,
    )
    return np.asarray(labels).astype(np.uint16)
