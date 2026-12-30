"""StarDist 3D inference: star-convex polyhedra, pretrained or from disk.

The general op beside ``starfun3d.segment_nuclei``, which it reuses for the
Galindo et al. models. Shares the 'stardist-tf' environment with both
StarDist 2D ops.
"""

from __future__ import annotations

import os
from enum import Enum
from typing import Annotated

import numpy as np

from opspec.op import Axes, op
from opspec.runtime import progress
from opspec.types import ImageOf, LabelsOf

from .._util import keep_loaded, modified, take_only_what_is_needed, to_gray
from .stardist2d import _normalize
from .starfun3d import _ZENODO

#: The model last asked for, kept loaded for the next call; see keep_loaded.
_loaded: dict = {}


class PretrainedModel(Enum):
    """StarDist's own 3D demo model, and the three of Galindo et al. (2023)
    by acquisition; see ``starfun3d``. All are for nuclei."""

    demo = "3D_demo"
    confocal = "confocal"
    sospim = "sospim"
    spinning = "spinning"


@op(env="stardist-tf")
def stardist3d(
    image: Annotated[ImageOf[np.ndarray], Axes("z", "y", "x", "c?")],
    model: PretrainedModel = PretrainedModel.demo,
    model_dir: Annotated[str, {"widget_type": "FileEdit", "mode": "d"}] = "",
    prob_thresh: Annotated[
        float,
        {"widget_type": "FloatSlider", "min": 0.0, "max": 1.0, "step": 0.05},
    ] = 0.0,
    nms_thresh: Annotated[
        float,
        {"widget_type": "FloatSlider", "min": 0.0, "max": 1.0, "step": 0.05},
    ] = 0.0,
    scale: Annotated[
        float, {"widget_type": "FloatSpinBox", "min": 0.1, "max": 10.0, "step": 0.1}
    ] = 1.0,
    scale_z: Annotated[
        float, {"widget_type": "FloatSpinBox", "min": 0.1, "max": 10.0, "step": 0.1}
    ] = 1.0,
    normalize: bool = True,
) -> LabelsOf[np.ndarray]:
    """Segment objects in a volume with a StarDist 3D model.

    Args:
        image: ZYX. A trailing channel axis is collapsed unless the model
            takes several.
        model: Which pretrained model to run. Ignored when ``model_dir`` is set.
        model_dir: A StarDist 3D model folder of your own (``config.json``).
        prob_thresh: Lower finds more objects. 0: the model's own threshold.
        nms_thresh: Lower allows less overlap. 0: the model's own threshold.
        scale: Resize Y and X by this factor for the prediction, so objects
            match the size the model was trained on.
        scale_z: Resize Z by this factor, e.g. to match the model's
            anisotropy.
        normalize: Percentile-normalize (1, 99.8) the volume first.

    Returns:
        A label volume, one integer per object.
    """
    take_only_what_is_needed()
    from stardist.models import StarDist3D

    if model_dir:
        path, key = os.path.normpath(model_dir), os.path.normpath(model_dir)
    elif model is PretrainedModel.demo:
        path, key = None, model.value
    else:
        from ophelper import assets

        path = str(
            assets.unzip_from_url(
                _ZENODO.format(name=model.value),
                f"starfun3d/{model.value}",
                marker="config.json",
            )
        )
        key = path

    def load():
        progress(f"Loading StarDist 3D model {os.path.basename(key)}")
        if path is None:
            return StarDist3D.from_pretrained(key)
        basedir, name = os.path.split(path)
        return StarDist3D(None, name=name, basedir=basedir)

    net = keep_loaded(_loaded, (key, modified(model_dir or None)), load)

    x = np.asarray(image)
    if x.ndim == 4 and net.config.n_channel_in == 1:
        x = to_gray(x)
    if normalize:
        x = _normalize(x, 1.0, 99.8)
        if x is None:
            progress("The volume is blank: nothing to segment")
            return np.zeros(np.shape(image)[:3], dtype=np.uint32)

    n_tiles = net._guess_n_tiles(x)
    progress(f"Predicting instances in {n_tiles} tiles")
    labels, _ = net.predict_instances(
        x,
        prob_thresh=prob_thresh or None,
        nms_thresh=nms_thresh or None,
        scale=None
        if scale == scale_z == 1.0
        else (scale_z, scale, scale) + (1,) * (x.ndim - 3),
        n_tiles=n_tiles,
        show_tile_progress=False,
    )
    return np.asarray(labels).astype(np.uint32)
