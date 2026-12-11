# scikit-ops

Image processing functions ("ops") you can use from Python, napari or Fiji.

Each op is a plain Python function. If you have its dependencies installed,
you can just call it. If you don't, scikit-ops runs it in its own environment
and builds that environment for you the first time, using
[Appose](https://github.com/apposed/appose). That helps with tools like
Cellpose, StarDist and YOLO, which each want their own versions of torch,
TensorFlow or numpy and don't get along in one install.

This is an early release. Expect things to change.

## Install

```sh
pip install --pre scikit-ops
```

## Try it

```python
import oprunner
from skop.ops.segment import cellpose4

with oprunner.Runner() as runner:
    result = runner.run(cellpose4, image=image)
```

The first run builds the Cellpose environment, which takes a few minutes.
After that it starts quickly.

## Use it from napari or Fiji

- [napari-skopkit](https://github.com/apposed/napari-skopkit) puts every op in
  a napari dock widget, with a form for its settings.
- [fiji-skopkit](https://github.com/apposed/fiji-skopkit) does the same for
  Fiji.

## What's in it

- Thresholding, smoothing, edge filters and morphology, from scikit-image
- Deconvolution (Richardson-Lucy, CPU or GPU) and PSF generators to go with it. 
- Segmentation: Cellpose, StarDist, InstanSeg, micro-sam and more
- Object detection: YOLO, FastSAM and MobileSAMv2

The repo also holds the three small packages that make this work: `opspec`
describes an op, `oprunner` runs it, and `ophelper` has helpers for writing
one.

## Docs

The docs are at <https://scikit-ops.readthedocs.io>. To write your own op,
start with
[Writing ops](https://scikit-ops.readthedocs.io/en/latest/opspec/writing-ops.html).

If you want to know why things are built the way they are, the design notes
are in [docs/](docs/README.md).

## Working on it

```sh
git clone https://github.com/apposed/scikit-ops
cd scikit-ops
uv sync
uv run pytest
```

Tests that need an op environment are skipped unless it's already built.
`uv run pytest --build-envs` builds them, which is slow the first time. The
notebooks need their own setup, described in
[notebooks/README.md](notebooks/README.md).
