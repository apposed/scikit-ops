"""Richardson-Lucy deconvolution on the CPU, with numpy.

Ported from tnia-python's ``tnia.deconvolution.richardson_lucy_np``. Where it
differed from the cupy version, the cupy behaviour won -- see the NB comments
below and ``richardson_lucy_cupy``, which this op is kept numerically
equivalent to.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np

from opspec.op import Axes, Overlap, PeakMemory, op
from opspec.runtime import cancel_requested, progress

from ._edges import pad_and_mask

# Floor for the divisions and the estimate: an iteration must not divide by
# zero, and intensities are non-negative by construction.
DELTA = 1e-6


def biggs_alpha(step, step_before, xp) -> float:
    """How far Biggs-Andrews acceleration extrapolates: the agreement of the last
    two steps, sum(g1 * g2) / sum(g2 * g2), clipped to [0, 1]; 0 until there are two.

    Biggs and Andrews (1997), Acceleration of iterative image restoration
    algorithms, Applied Optics 36(8), 1766-1775. ``xp`` is numpy or cupy.
    """
    if step is None or step_before is None:
        return 0.0
    denominator = float(xp.sum(step_before * step_before))
    if denominator <= 0:
        return 0.0
    return min(max(float(xp.sum(step * step_before)) / denominator, 0.0), 1.0)


#: Non-circulant: half the PSF's size on each axis, as far as the PSF can
#: reach. Safe, but often more than needed, since a PSF's edges are mostly
#: dark. Circulant: 10 px, as clij2-fft and tnia-python use. A Tiler can
#: change either.
_OVERLAP = Overlap(param="psf", of="shape", scale=0.5, only_if="noncirc", otherwise=10)
#: Non-circulant pads by half the PSF on each side; circulant doesn't pad.
_PAD = Overlap(param="psf", of="shape", scale=0.5, only_if="noncirc")


@op(
    env="skimage",
    # As richardson_lucy_cupy: the mask tiled the same as the image, z never
    # cut. In RAM and in float64, numpy's FFT precision, counted on the padded
    # size. Measured with tracemalloc (2026-12-27, real FFTs): 13.1-14.1 plain,
    # 16.1-17.1 accelerated (the previous estimate and the last two steps).
    # Declared 15 and 18: above the highest measured, as margin.
    tile=("image", "mask"),
    split=("y", "x"),
    overlap=_OVERLAP,
    peak_memory=PeakMemory(18, "float64", only_if="accelerate", otherwise=15),
    pad=_PAD,
    merge="blend",
)
def richardson_lucy(
    image: Annotated[np.ndarray, Axes("z?", "y", "x")],
    psf: np.ndarray,
    num_iters: Annotated[int, {"min": 1, "max": 1000}] = 10,
    noncirc: bool = False,
    mask: np.ndarray | None = None,
    accelerate: bool = False,
) -> np.ndarray:
    """Deconvolve an image by the Richardson-Lucy algorithm.

    Args:
        image: The image to deconvolve.
        psf: The point spread function. Need not match the image's shape.
        num_iters: How many iterations to run.
        noncirc: Whether to use non-circulant edge handling, which pads the
            image out rather than treating it as wrapping around.
        mask: Optional array the shape of the image, zero at pixels that
            should not be considered -- saturated ones, say. They are held out
            of the deconvolution and their original values restored at the end.
        accelerate: Whether to use Biggs-Andrews acceleration, which reaches
            about the same result in far fewer iterations -- and so also the
            stage where noise is amplified: lower num_iters when it is on.

    Returns:
        The deconvolved image, as float64.

    Note:
        numpy's FFT promotes float32 to float64, so passing 32-bit input to
        save memory does not work here; the result is float64 regardless.
    """
    padded = pad_and_mask(image, psf, noncirc, mask)
    image, psf, htones = padded.image, padded.psf, padded.htones

    # Real FFTs: a real image's spectrum is symmetric, so rfftn keeps half of
    # it -- about half the memory of fftn, and faster.
    axes = tuple(range(image.ndim))

    def fft(x):
        return np.fft.rfftn(x, axes=axes)

    def ifft(spectrum):
        return np.fft.irfftn(spectrum, s=image.shape, axes=axes)

    otf = fft(np.fft.ifftshift(psf))
    otf_conj = np.conjugate(otf)
    del psf  # only the OTF is needed from here on

    htones = ifft(fft(htones) * otf_conj)
    htones[htones < DELTA] = 1.0

    # NB: the numpy original seeded the circulant case with the image itself.
    # Both backends now start from a flat sheet at the image's mean, which is
    # what the cupy version did and what the non-circulant case always needed.
    estimate = np.full_like(image, image.mean())
    previous = estimate
    step, step_before = None, None

    for i in range(num_iters):
        if cancel_requested():
            break
        progress(f"Iteration {i + 1} of {num_iters}", i, num_iters)

        # Biggs-Andrews: start the update from a step along the last one,
        # sized by how the last two steps agree (none in the first two).
        start = estimate
        if accelerate:
            start = estimate + biggs_alpha(step, step_before, np) * (
                estimate - previous
            )
            start[start < DELTA] = DELTA

        # the spectra are multiplied in place, so one is live at a time
        spectrum = fft(start)
        spectrum *= otf
        reblurred = ifft(spectrum)
        reblurred[reblurred < DELTA] = DELTA
        spectrum = fft(image / reblurred)
        spectrum *= otf_conj
        correction = ifft(spectrum)
        del spectrum
        correction[correction < 0] = DELTA
        previous = estimate
        estimate = start * correction / htones
        estimate[estimate < 0] = DELTA
        if accelerate:
            step, step_before = estimate - start, step

    progress("Deconvolution complete", num_iters, num_iters)
    return padded.crop_and_restore(estimate)
