"""Segmentation ops: label the objects in an image.

Each op here gets a module of its own, because each brings its own
environment, its own pretrained models and its own supporting types. The
re-exports below are the namespace's public surface -- written out rather
than generated, so that an IDE can offer them.
"""

from __future__ import annotations

from .cellpose4 import cellpose4, cellpose4_3d
from .cellpose3 import cellpose3, cellpose3_3d
from .microsam import microsam, microsam_3d
from .microsam2 import microsam2
from .monai_unet import monai_unet
from .stardist2d import stardist2d_fluo, stardist2d_he
from .stardist3d import stardist3d
from .starfun3d import segment_nuclei
from .unseg import unseg

__all__ = [
    "cellpose4",
    "cellpose4_3d",
    "cellpose3",
    "cellpose3_3d",
    "microsam",
    "microsam_3d",
    "microsam2",
    "monai_unet",
    "segment_nuclei",
    "stardist3d",
    "stardist2d_fluo",
    "stardist2d_he",
    "unseg",
]
