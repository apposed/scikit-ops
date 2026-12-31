# Writing ops

An op is a plain Python function with an `@op` decorator, with optional
arguments that set the environment and tiling. The op's parameters are
annotated to show their role, type, the axes to process, and other information.

## The decorator

`@op` marks a function as an op. It doesn't change the function, so calling
it directly still works. The op decorator arguments set which environment the op runs in, and optionally
whether it needs tiling. 

### Op definition and environment specification

If an op does not define the 'env' ... it runs in the host.

```python
from opspec.op import op

@op                     # runs in the host environment
def invert(image): ...
```

With an `env`, it runs in a worker for that environment:

```python
@op(env="skimage")      # runs in a worker environment
def smooth(image, sigma=2.0): ...
```

- `env`: the environment (the installed packages). Ops with the same `env`
  share one worker.

`env="name"` refers to `envs/<name>/pixi.toml` next to the op's package. The
runner builds it with pixi on first use. For a hypothetical
project called my-ops:

```
my-ops/
  envs/numpy_1x/pixi.toml       # ordinary pixi file: numpy<2, my-ops, oprunner, ...
  src/my_ops/simulation.py      # @op(env="numpy_1x")
```

Each environment installs the project itself, pinned to the same version, and
`oprunner`, so the worker has the op's code and can run it:

```toml
[pypi-dependencies]
my-ops = "==0.1.0"
oprunner = ">=0.1.0.dev0"
```

Only pixi is supported so far.

### Tiling

Tiling hints are optional. The runner can use this information to tile an
input that the op cannot process in memory. Note that it is not just a matter
of the input fitting in memory, but also the other parameters and any computation
buffers (for example FFTs, conv-nets, etc.) that the algorithm needs.

Tiling uses the following:

- `tile`: the inputs that will be tiled the same way
- `split`: the axes for tiling (default: any axis)
- `overlap`: how far each tile goes past the edge, in pixels or as a
  function of a parameter
- `peak_memory`: how many times the input size the op needs for computation
  buffers
- `pad`: how far the op pads its input on each side (an FFT pads by part of
  its kernel); `peak_memory` then counts the padded size
- `merge`: how the tiles are put back together, `"crop"` (keep each tile's
  core, drop the overlap) or `"blend"` (neighbours mixed)

#### Overlap

Overlap: this is a structure that must be implemented, which describes the padding needed in
terms of pixels, or as a multiplier (scale) of an input.

| Field | Meaning | Default |
|---|---|---|
| `pixels` | padding in pixels | 0 |
| `param` | the input the padding is a multiplier of, for example `sigma` | none |
| `scale` | the multiplier | 1 |
| `of` | `"shape"` if the input is an array; then the padding is scale × its size on each axis | none |
| `only_if` | an on/off input; scale is only used when it's on | none |
| `otherwise` | padding in pixels when it's off | 0 |

#### PeakMemory

PeakMemory: this is a structure that must be implemented, which describes the memory the op
needs, as a multiplier (scale) of the input's size.

| Field | Meaning | Default |
|---|---|---|
| `scale` | the multiplier: how many copies of the input the op holds at once | required |
| `dtype` | the type of those copies, for example `float32` | the input's |
| `fixed` | memory, in bytes, that doesn't depend on the input, for example a model's weights | 0 |
| `device` | `"cpu"` (main memory) or `"gpu"` (GPU memory) | `"cpu"` |
| `only_if` | an on/off input; scale is only used when it's on | none |
| `otherwise` | the multiplier when it's off | none |

Example op decorators with tiling. A simple one:

```python
@op(env="skimage", tile="image", overlap=16, merge="crop")
def smooth(image: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    return skimage.filters.gaussian(image, sigma)
```

And one with all the hints:

```python
@op(
    env="cupy",
    tile=("image", "mask"),         # list of inputs that will be tiled
    split=("y", "x"),               # axes for tiling
    overlap=Overlap(param="psf", of="shape", scale=0.5),  # an overlap that is a function of a parameter
    peak_memory=PeakMemory(16, "float32", device="gpu"),  # op needs 16 times input for computational buffers
    merge="blend",                  # blend using merge
)
```

#### Memory that depends on a flag

Some ops need more memory when an option is on. Richardson-Lucy keeps three
extra arrays when `accelerate=True`, so it needs 18 copies of the input
instead of 15. `only_if` names the flag, and `otherwise` is the number to use
when it is off:

```python
@op(
    env="cupy",
    tile="image",
    peak_memory=PeakMemory(18, "float32", device="gpu", only_if="accelerate", otherwise=15),
)
def richardson_lucy_cupy(image, psf, num_iters=10, accelerate=False): ...
```

The runner checks `accelerate` on each call: 18 copies when it is true, 15
when it is false. `overlap` and `pad` take `only_if` and `otherwise` the same
way. For anything more than one on/off flag, give the op a `sizing` function.

## Annotations

### Roles

A **role** defines how a parameter will be used: `ImageOf`, `LabelsOf`,
`MasksOf`, `BoxesOf` or `PointsOf`. Together, a role and an array type work like
a template: `ImageOf[np.ndarray]` is an image held in a numpy array. The caller
and the op can both use the role to decide how to handle the parameter; for
example, a renderer may display labels differently from images.

### Types

An array parameter has both a type and a dtype. The **array type** is the
container the op receives: `np.ndarray` for numpy only, or `Array` for any
array (numpy, cupy, dask, zarr, xarray). The **dtype** is the kind of number
inside it: `uint8`, `uint16`, `float32` and so on.

| Annotation | It means |
|---|---|
| `ImageOf[np.ndarray]` | an image that uses numpy array |
| `ImageOf[Array]` | an image of an Array type; the op uses only `shape`, `dtype` and indexing |
| `ImageOf[MyArrayProtocol]` | an image that uses a hypothetical array protocol |
| `LabelsOf[np.ndarray]` | a label that uses numpy array |
| `MasksOf`, `BoxesOf`, `PointsOf` | other roles |

### Axes

Annotations can also have **Axes** hints, which the caller can use to slice the
inputs correctly. For example, an op that works only on x and y for a parameter
can express this with `Axes("y", "x")`, and the caller can then slice a
(z, y, x) input properly, passing the op one plane at a time.

| Annotation | It means |
|---|---|
| `Annotated[ImageOf[np.ndarray], Axes("y", "x")]` | 2-D; stacks are looped |
| `Annotated[ImageOf[np.ndarray], Axes("y", "x", "c?")]` | 2-D, plus a channel axis if there is one |
| `Annotated[ImageOf[np.ndarray], Axes(variadic=True)]` | any number of axes; the op handles them, nothing is looped |

### Dtype

Annotations can also have a **Dtype** hint, which lists the dtypes (the kind of
number in the array, such as `uint8` or `float32`) the op accepts. The caller
can use it to convert the input, or to warn, before calling the op.

| Annotation | It means |
|---|---|
| `Annotated[ImageOf[np.ndarray], Dtype("uint8", "uint16")]` | only these dtypes |

### Plain Python

opspec also records ordinary Python types, so a caller (even
one in another language, like Fiji) can describe each parameter without
importing the op. What it shows for them is up to the caller: napari, for
example, shows a choice as a dropdown and a path as a file picker.

| In the signature | opspec records |
|---|---|
| `method: Method` (an `Enum`) | a choice, from `Method`'s members |
| `path: Path` | a path |
| `x: X \| None = None` | optional |
| `Annotated[float, {"min": 0, "max": 10}]` | widget hints, passed on as they are |
| docstring `Args:` | each parameter's description |

### Outputs

An op can give back its result three ways: return it (the usual
way), fill a buffer the caller passes in (`Out`), or change one of its inputs in
place (`Mut`).

| Annotation | It means |
|---|---|
| `-> NamedTuple` | several named outputs |
| `-> LabelsOf[np.ndarray] \| None` | the output may be missing |
| `Out[ImageOf[np.ndarray]]` | the caller allocates the output, the op fills it |
| `Mut[ImageOf[np.ndarray]]` | the op changes this input in place |

### Picking an op

For ops that come in versions, like CPU and GPU:

| Annotation | It means |
|---|---|
| `Choices(cpu=..., gpu=...)` | the caller picks one of these ops |
| `ParamsFor("decon_op")` | the settings of the op that was picked |

### Aliases

A long annotation can be given a short alias and then used like any other type.
The alias means exactly the same as the long form, so it still carries the role
and the axes:

```python
from typing import Annotated

import numpy as np
from opspec.op import Axes, op
from opspec.types import ImageOf

Plane = Annotated[ImageOf[np.ndarray], Axes("y", "x", "c?")]


@op
def smooth(image: Plane, sigma: float = 2.0) -> np.ndarray: ...
```

## Examples

### A simple op

```python
import numpy as np
from opspec.op import op
from opspec.types import ImageOf

@op(env="skimage")
def smooth(image: ImageOf[np.ndarray], sigma: float = 2.0) -> ImageOf[np.ndarray]:
    """Gaussian blur.

    Args:
        image: The image to blur.
        sigma: Blur width, in pixels.
    """
    from skimage.filters import gaussian  # heavy imports go inside

    return gaussian(image, sigma)
```

### An op that works on any 3D array

```python
from typing import Annotated

from opspec.op import Axes, op
from opspec.types import Array, ImageOf

@op
def middle_plane(
    image: Annotated[ImageOf[Array], Axes("z", "y", "x")],
) -> ImageOf[Array]:
    """The middle z plane. The op only indexes, so a zarr or dask volume
    is never loaded whole."""
    return image[image.shape[0] // 2]
```

### An op with a Labels role return type

This op also takes an enumeration (`Method`), and the `blur` parameter is
annotated with a min and max. This information can be used to create a GUI,
for example a dropdown for `method` and a slider for `blur`.

```python
from enum import Enum
from typing import Annotated

import numpy as np
from opspec.op import op
from opspec.types import ImageOf, LabelsOf

class Method(Enum):
    otsu = "otsu"
    li = "li"

@op(env="skimage")
def threshold(
    image: ImageOf[np.ndarray],
    method: Method = Method.otsu,
    blur: Annotated[float, {"min": 0.0, "max": 10.0}] = 1.0,
) -> LabelsOf[np.ndarray]:
    from skimage import filters, measure

    smoothed = filters.gaussian(image, blur)
    cutoff = getattr(filters, f"threshold_{method.value}")(smoothed)
    return measure.label(smoothed > cutoff)
```

### A 2-D op, run on stacks

```python
from typing import Annotated

import numpy as np
from opspec.op import Axes, op
from opspec.types import ImageOf, LabelsOf

@op(env="stardist")
def nuclei(
    image: Annotated[ImageOf[np.ndarray], Axes("y", "x")],
    probability: Annotated[float, {"min": 0.0, "max": 1.0}] = 0.5,
) -> LabelsOf[np.ndarray]:
    from stardist.models import StarDist2D

    model = StarDist2D.from_pretrained("2D_versatile_fluo")
    labels, _ = model.predict_instances(image, prob_thresh=probability)
    return labels
```

### Two outputs, one optional

```python
from typing import Annotated, NamedTuple

import numpy as np
from opspec.op import Axes, op
from opspec.types import ImageOf, LabelsOf

class NucleiAndCells(NamedTuple):
    nuclei: LabelsOf[np.ndarray]
    cells: LabelsOf[np.ndarray] | None  # None: nothing to show

@op(env="pytorch")
def nuclei_and_cells(
    image: Annotated[ImageOf[np.ndarray], Axes("y", "x", "c?")],
    find_cells: bool = True,
) -> NucleiAndCells:
    nuclei = np.zeros(image.shape[:2], np.int32)  # the model goes here
    cells = nuclei.copy() if find_cells else None
    return NucleiAndCells(nuclei, cells)
```

### Weights from a file

```python
from pathlib import Path

import numpy as np
from opspec.op import op
from opspec.types import ImageOf, LabelsOf

@op(env="pytorch")
def custom_model(image: ImageOf[np.ndarray], weights: Path) -> LabelsOf[np.ndarray]:
    import torch

    model = torch.load(weights, weights_only=False)
    return model(image)
```

### Writing into the caller's array

```python
from typing import Annotated

import numpy as np
from opspec.op import Dtype, Out, op
from opspec.types import ImageOf

UNSIGNED = Dtype("uint8", "uint16")  # max - image stays positive

@op(env="skimage")
def invert(
    image: Annotated[ImageOf[np.ndarray], UNSIGNED],
    result: Out[Annotated[ImageOf[np.ndarray], UNSIGNED]],
) -> None:
    result[...] = image.max() - image
```

### Tiled on the GPU

```python
from typing import Annotated

import numpy as np
from opspec.op import Axes, Dtype, Overlap, PeakMemory, op
from opspec.types import ImageOf

HALF_PSF = Overlap(param="psf", of="shape", scale=0.5)

@op(
    env="cupy",
    tile="image",
    split=("y", "x"),
    overlap=HALF_PSF,
    peak_memory=PeakMemory(16, "float32", device="gpu"),
    pad=HALF_PSF,  # the FFT pads by half the PSF too
    merge="blend",
)
def deconvolve(
    image: Annotated[ImageOf[np.ndarray], Axes("z?", "y", "x"), Dtype("float32")],
    psf: Annotated[np.ndarray, Dtype("float32")],
    iterations: int = 10,
) -> ImageOf[np.ndarray]:
    import cupy as cp

    ...  # Richardson-Lucy on the GPU
    return image
```

### A workflow: ops calling ops

```python
from collections.abc import Callable
from typing import Annotated

import numpy as np
from my_ops import deconvolve, gaussian_psf  # ops from above
from opspec.op import Choices, ParamsFor, op
from opspec.types import ImageOf

@op  # no environment: runs where it's called
def deconvolve_with_psf(
    image: ImageOf[np.ndarray],
    psf_op: Annotated[Callable, Choices(gaussian=gaussian_psf)] = gaussian_psf,
    psf_args: Annotated[dict | None, ParamsFor("psf_op")] = None,
    decon_op: Annotated[Callable, Choices(cpu=deconvolve)] = deconvolve,
    decon_args: Annotated[dict | None, ParamsFor("decon_op", binds=("image", "psf"))] = None,
) -> ImageOf[np.ndarray]:
    from opspec.runtime import run

    psf = run(psf_op, **(psf_args or {}))
    return run(decon_op, image=image, psf=psf, **(decon_args or {}))
```
