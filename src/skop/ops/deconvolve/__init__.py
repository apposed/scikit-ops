"""Deconvolution: undo the blur a microscope's PSF imposed.

One op per backend, because ``@op(env=...)`` is fixed per function and the
backends need different environments -- ``richardson_lucy`` runs anywhere,
``richardson_lucy_cupy`` needs an NVIDIA GPU, ``richardson_lucy_clij2fft``
any OpenCL GPU. The numpy and cupy ops implement the same iteration and are
held numerically equivalent by a test; clij2-fft's edges and starting point
differ a little, so it agrees with them only roughly. All three take the same
parameters, so a caller that can choose is choosing on speed alone.

PSFs to feed them live in ``skop.ops.kernels``, and the workflow that pairs
one with a deconvolver is ``skop.ops.workflows.deconvolve``.
"""

from __future__ import annotations

from .richardson_lucy import richardson_lucy
from .richardson_lucy_clij2fft import richardson_lucy_clij2fft
from .richardson_lucy_cupy import richardson_lucy_cupy

__all__ = ["richardson_lucy", "richardson_lucy_clij2fft", "richardson_lucy_cupy"]
