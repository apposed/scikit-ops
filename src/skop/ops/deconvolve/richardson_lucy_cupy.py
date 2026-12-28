"""Richardson-Lucy deconvolution on an NVIDIA GPU, with cupy.

Ported from tnia-python's ``tnia.deconvolution.richardson_lucy``. The
iteration is the same one ``richardson_lucy`` runs, and the two are held
numerically equivalent by a test; what differs is where the arrays live.

Dropped in the port: the RMSE-against-truth tracking (a benchmarking concern,
not an op's), ``do_unpad`` (an op returns something the caller can use), and
the memory-pool diagnostics.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np

from opspec.op import Axes, Overlap, PeakMemory, op
from opspec.runtime import cancel_requested, progress

from ._edges import pad_and_mask
from .richardson_lucy import DELTA, biggs_alpha

#: Non-circulant: half the PSF's size on each axis, as far as the PSF can
#: reach. Safe, but often more than needed, since a PSF's edges are mostly
#: dark. Circulant: 10 px, as clij2-fft and tnia-python use. A Tiler can
#: change either.
_OVERLAP = Overlap(param="psf", of="shape", scale=0.5, only_if="noncirc", otherwise=10)
#: Non-circulant pads by half the PSF on each side; circulant doesn't pad.
_PAD = Overlap(param="psf", of="shape", scale=0.5, only_if="noncirc")


@op(
    env="cupy",
    # The mask is tiled the same as the image; the PSF is given whole to every
    # tile. z is never cut: a PSF is usually long in z, and cutting there
    # costs the most overlap for the least gain.
    tile=("image", "mask"),
    split=("y", "x"),
    overlap=_OVERLAP,
    # On the GPU, in float32, counted on the padded size. Measured as cupy's
    # memory pool high-water mark, cuFFT work areas included (2026-12-27, real
    # FFTs): 13.1-13.9 plain, 16.1 accelerated (the previous estimate and the
    # last two steps). (Complex FFTs measured 18-22, and half the speed.)
    # Declared 15 and 18: above the highest measured (13.9 and 16.1), as margin.
    peak_memory=PeakMemory(
        18, "float32", device="gpu", only_if="accelerate", otherwise=15
    ),
    pad=_PAD,
    merge="blend",
)
def richardson_lucy_cupy(
    image: Annotated[np.ndarray, Axes("z?", "y", "x")],
    psf: np.ndarray,
    num_iters: Annotated[int, {"min": 1, "max": 1000}] = 10,
    noncirc: bool = False,
    mask: np.ndarray | None = None,
    accelerate: bool = False,
) -> np.ndarray:
    """Deconvolve an image by the Richardson-Lucy algorithm, on the GPU.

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
        The deconvolved image, as float32, back in host memory.

    Note:
        cupy's FFT works in single precision, so this runs in float32 where
        ``richardson_lucy`` runs in float64. Expect the two to agree to
        single-precision tolerance, not exactly.
    """
    import cupy as cp

    # Masking and padding happen on the host, so only what the iteration needs
    # is uploaded -- and in float32, which is all cupy's FFT will give back.
    padded = pad_and_mask(image, psf, noncirc, mask, dtype=np.float32)
    image = cp.asarray(padded.image)
    psf = cp.asarray(padded.psf)
    htones = cp.asarray(padded.htones)

    # Real FFTs, as in richardson_lucy: half the spectrum memory of fftn, and
    # measured about twice as fast here.
    def fft(x):
        return cp.fft.rfftn(x)

    def ifft(spectrum):
        return cp.fft.irfftn(spectrum, s=image.shape)

    otf = fft(cp.fft.ifftshift(psf))
    otf_conj = cp.conjugate(otf)
    del psf  # only the OTF is needed from here on

    htones = ifft(fft(htones) * otf_conj)
    htones[htones < DELTA] = 1.0

    estimate = cp.full_like(image, float(image.mean()))
    previous = estimate
    step, step_before = None, None

    for i in range(num_iters):
        if cancel_requested():
            break
        progress(f"Iteration {i + 1} of {num_iters}", i, num_iters)

        # Biggs-Andrews, as in richardson_lucy.
        start = estimate
        if accelerate:
            start = estimate + biggs_alpha(step, step_before, cp) * (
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

        # Wait for the iteration actually to finish. Every cupy call above
        # queues work and returns at once, so without this the loop issues all
        # num_iters iterations in a few milliseconds -- reporting each -- and
        # then blocks on the transfer at the end. The bar would sweep to 100%
        # and sit there while the GPU did the work, and Cancel would arrive
        # long after every iteration had been queued and so do nothing.
        #
        # The cost is that the queue can no longer run ahead. For FFTs this
        # size that is small, and a progress bar that lies is worse.
        cp.cuda.runtime.deviceSynchronize()

    progress("Deconvolution complete", num_iters, num_iters)
    return padded.crop_and_restore(cp.asnumpy(estimate))
