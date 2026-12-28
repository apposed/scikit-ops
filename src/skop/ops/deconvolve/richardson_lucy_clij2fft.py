"""Richardson-Lucy deconvolution on any OpenCL GPU, with clij2-fft.

clij2-fft runs the iterations in native code (OpenCL and clFFT), so it works on
NVIDIA, AMD, Intel and Apple GPUs alike, and it is the implementation Fiji's
CLIJ deconvolution uses. It is the same algorithm as ``richardson_lucy``, but
its edges and starting point differ a little, so the two agree only roughly:

- circulant: clij2-fft extends the image to an FFT-friendly size by reflection
  and starts from the image itself;
- non-circulant: it starts from a flat sheet at the image's mean, as here;
- with a mask: clij2-fft's ``richardson_lucy_interpolate``, which always handles
  edges non-circulantly; masked pixels get their original values back.

Every iteration runs in one native call, so progress jumps from start to end,
and Cancel cannot stop a run once it has started.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np

from opspec.op import Axes, Overlap, PeakMemory, op
from opspec.runtime import progress

#: Non-circulant: half the PSF's size on each axis, as far as the PSF can
#: reach. Safe, but often more than needed, since a PSF's edges are mostly
#: dark. Circulant: 10 px, as clij2-fft and tnia-python use. A Tiler can
#: change either.
_OVERLAP = Overlap(param="psf", of="shape", scale=0.5, only_if="noncirc", otherwise=10)
#: Non-circulant pads by half the PSF on each side; circulant doesn't pad.
_PAD = Overlap(param="psf", of="shape", scale=0.5, only_if="noncirc")


@op(
    env="clij2fft",
    # As richardson_lucy_cupy: the mask tiled the same as the image, z never cut.
    tile=("image", "mask"),
    split=("y", "x"),
    overlap=_OVERLAP,
    # On the GPU, in float32, counted on the padded size: clij2-fft's own
    # planner's 12 image-sized buffers, 15 with acceleration. Measured on the
    # bars data: about 10 and 13 including the OpenCL context.
    # Declared 12 and 15, clij2-fft's own planner values: above the measured, as margin.
    peak_memory=PeakMemory(
        15, "float32", device="gpu", only_if="accelerate", otherwise=12
    ),
    pad=_PAD,
    merge="blend",
)
def richardson_lucy_clij2fft(
    image: Annotated[np.ndarray, Axes("z?", "y", "x")],
    psf: np.ndarray,
    num_iters: Annotated[int, {"min": 1, "max": 1000}] = 10,
    noncirc: bool = False,
    mask: np.ndarray | None = None,
    accelerate: bool = False,
) -> np.ndarray:
    """Deconvolve an image by the Richardson-Lucy algorithm, on any OpenCL GPU.

    Args:
        image: The image to deconvolve.
        psf: The point spread function. Need not match the image's shape.
        num_iters: How many iterations to run.
        noncirc: Whether to use non-circulant edge handling, which pads the
            image out rather than treating it as wrapping around.
        mask: Optional array the shape of the image, zero at pixels that
            should not be considered -- saturated ones, say. They are held out
            of the deconvolution and their original values restored at the end.
            With a mask the edges are always handled non-circulantly.
        accelerate: Whether to use Biggs-Andrews acceleration, which reaches
            about the same result in far fewer iterations -- and so also the
            stage where noise is amplified: lower num_iters when it is on.
            Needs clij2-fft 0.32 or newer, and no mask.

    Returns:
        The deconvolved image, as float32.
    """
    import inspect

    from clij2fft.libs import getlib
    from clij2fft.richardson_lucy import (
        richardson_lucy,
        richardson_lucy_interpolate,
        richardson_lucy_nc,
    )

    if accelerate and "accelerate" not in inspect.signature(richardson_lucy).parameters:
        raise RuntimeError(
            "accelerate needs clij2-fft 0.32 or newer; this environment has an older one"
        )
    if accelerate and mask is not None:
        raise ValueError("clij2-fft cannot accelerate a masked deconvolution")

    # clij2-fft works on 3D float32 arrays: a 2D image is one plane
    flat = image.ndim == 2
    image = np.asarray(image, dtype=np.float32)
    psf = np.asarray(psf, dtype=np.float32)
    if flat:
        image = image[np.newaxis]
    if psf.ndim == 2:
        psf = psf[np.newaxis]
    psf = psf / psf.sum()
    accel = {"accelerate": True} if accelerate else {}

    progress("Deconvolving on the GPU with clij2-fft", 0, num_iters)
    lib = getlib()
    try:
        if mask is not None:
            valid = (np.asarray(mask) != 0).astype(np.float32)
            if flat:
                valid = valid[np.newaxis]
            # NB: richardson_lucy_interpolate still reads the image at invalid
            # pixels, so zero them first, as pad_and_mask does for the others.
            result, _, _ = richardson_lucy_interpolate(
                image * valid, psf, num_iters, valid=valid, lib=lib
            )
            result = np.where(valid > 0, result, image)
        elif noncirc:
            result = richardson_lucy_nc(image, psf, num_iters, lib=lib, **accel)
        else:
            result = richardson_lucy(image, psf, num_iters, lib=lib, **accel)
    finally:
        lib.cleanup()

    progress("Deconvolution complete", num_iters, num_iters)
    return result[0] if flat else result
