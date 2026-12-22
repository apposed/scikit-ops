# Running ops

## Runner protocol

- A runner is anything with a `run(op, args, ...)` method that calls an op
  and returns its result:
  [`opspec.runner.Runner`](https://github.com/apposed/scikit-ops/blob/main/opspec/src/opspec/runner.py).
- A runner does not have to handle all of the op's description:
  environment, axes, memory.
- Simple: run the op in another thread. Complex: build environments with
  pixi, tile, and schedule jobs across GPUs or an HPC cluster.
- [oprunner](https://github.com/apposed/scikit-ops/tree/main/oprunner) is
  scikit-ops' implementation. It:
  - runs ops in worker environments, via appose
  - reads the op's types, so the right kind of array gets passed (numpy, if
    the op needs it)
  - loops over the axes the op doesn't handle, from its axes annotation
  - tiles from its memory information

## Calling the runner

```python
from oprunner import Runner
from skop.ops.smooth import gaussian

runner = Runner()
blurred = runner.run(gaussian, image=image, sigma=2.0)
```

Workers stay up between calls, so the second run is quick. `runner.close()`
stops them, or use `with Runner() as runner:` to stop them at the end.

## Calling an op directly

Every op is also a plain function, and can be called like one:

```python
blurred = gaussian(image, sigma=2.0)     # here, in this interpreter
```

It runs in your current environment, so the op's dependencies have to be
installed there. No worker, no other process, no thread: set a breakpoint and
step through it, or test it like any other function.

## Additional inputs

`run` can take extra arguments in addition to the ops arguments.  The additional arguments set how to run the op. 

```python
runner.run(stardist2d_fluo, image=stack, prob_thresh=0.5,  # the op's arguments
           axes={"image": list("zyx")})                    # how to run it
```

| Option | What it does |
|---|---|
| `axes={"image": list("zyx")}` | the array's axes types; the runner can use these to slice properly |
| `memory="2G"` | maximum amount of memory the op can use, the op may use tiling to fit it |
| `tiler=Tiler(memory=0.5, overlap=16)` | tiling choices; `Tiler.off()` never tiles |
| `out=array` | writes the result there (numpy, zarr, HDF5) |
| `variant="cuda"` | uses a named pixi sub-environment, for when an environment comes in versions. For example a `cuda` version for computers with an NVIDIA GPU, and a plain one for computers without (like Macs) |
| `on_progress=fn` | calls `fn` with each progress event |
| `on_start=fn` | calls `fn` with the running task, to cancel it |
| `args={"image": stack}` | the op's arguments as a dict, instead of as keywords |
| `plans={"image": p}` | a plan from `opspec.plan.plan()`, when you want to pick which axes get looped (see below) |

`Runner(debug=True)` prints the worker's output and errors.

## Examples

### Progress

```python
from skop.ops.toy import slow_sum

def show(event):
    if event.message:                 # the first event only marks the start
        print(event.message, event.current, event.maximum)

total = runner.run(slow_sum, image=image, on_progress=show)
```

### Cancel

```python
import threading

def cancel_soon(task):
    threading.Timer(2.0, task.cancel).start()

runner.run(slow_sum, image=image, steps=100, on_start=cancel_soon)
```

The op stops at its next `cancel_requested()` check; `slow_sum` returns the
sum so far.

### A 2-D op on a stack

The op's annotation lists what it runs on:

```python
@op(env="stardist-tf")
def stardist2d_fluo(
    image: Annotated[ImageOf[np.ndarray], Axes("y", "x", "c?")],  # one plane
    ...
```

The call gives the data's axes:

```python
from skop.ops.segment.stardist2d import stardist2d_fluo

labels = runner.run(stardist2d_fluo, image=stack, axes={"image": list("zyx")})
```

The runner matches the two: `y` and `x` go to the op, and it is called once
per `z`.

### Choosing how to slice and loop through axes 

`axes` is just the axes of the image in order, not what you want processed. You
need the names when the order is unusual (like `yzxt`) or there's a channel.

A 2-D op on a `tzyx` array gets called once for every `t` and `z`:

```python
result = runner.run(smooth2d, image=data, axes={"image": list("tzyx")})  # 5 x 20 = 100 calls
```

If the op can take extra axes (`Axes("y", "x", variadic=True)`) it gets the
whole thing in one call. If you'd rather loop, make a plan and say what to do
with the extra axes. We call these dispositions, and you give them by axis
index (0 is `t` here):

- `"iterate"` loops over the axis
- `"pass"` hands it to the op
- `"select"` takes one slice, at `position`

```python
from opspec.plan import plan

p = plan(smooth, "image", data, list("tzyx"), dispositions={0: "iterate"})  # loop over t, op gets zyx
result = runner.run(smooth, image=data, plans={"image": p})
```

Just the plane napari is showing:

```python
p = plan(smooth2d, "image", data, list("tzyx"),
         dispositions={0: "select", 1: "select"}, position={"t": 2, "z": 10})
```

### Too big for memory

The caller decides the memory budget: a share of the available memory, or a
size. The lead developer of a napari runner could give ops 40% of the GPU; a
user could choose in a setting; a notebook author could pick a size. Not
given: 85%.

#### Deconvolution

- The PSF sets the overlap; `memory` sets the budget, or `Tiler` a tile size.

```python
from oprunner import Tiler
from skop.ops.deconvolve import richardson_lucy_cupy
from skop.ops.kernels.psf import gaussian_psf

psf = runner.run(gaussian_psf, xy_dim=64, xy_sigma=2.0, z_dim=32, z_sigma=3.0)

result = runner.run(richardson_lucy_cupy, image=volume, psf=psf, memory="4G")
result = runner.run(richardson_lucy_cupy, image=volume, psf=psf,
                    tiler=Tiler(tile_shape=(64, 512, 512)))
```

#### PyTorch model

- A sizing op, `@op(..., sizing=...)`, reads the model in the op's
  environment and works out the overlap and memory.

```python
from skop.ops.segment.monai_unet import monai_unet

labels = runner.run(monai_unet, image=volume, model="models/vessels.pth")
labels = runner.run(monai_unet, image=volume, model="models/vessels.pth",
                    memory=0.4)
```

### Into a zarr array

```python
import zarr

store = zarr.open("result.zarr", mode="w", shape=volume.shape, dtype="float32")
runner.run(richardson_lucy_cupy, image=volume, psf=psf, out=store)
```

### Environments

```python
from skop.ops.segment.cellpose4 import cellpose4

env = runner.env_for(cellpose4)
env.config                            # .../envs/pytorch/pixi.toml
env.folder                            # ~/.local/share/appose/scikit-ops--pytorch

runner.environment_status("pytorch")  # "ready", "stale" or "missing"
runner.ensure_environment("pytorch")  # build it now, and say so
```

### Build progress

```python
def building(title, current, maximum):
    print(title, current, maximum)    # "Solving", "Installing conda packages", ...

runner.subscribe_build_progress(building)
```

### Releasing GPU memory

```python
runner.release("pytorch")                  # drop the models ops keep loaded, give back the cache
runner.release("stardist-tf", close=True)  # TensorFlow only lets go when its worker stops
```

### Finding ops

```python
from oprunner import discover

specs, failures = discover("skop.ops")
for spec in specs:
    print(spec.name, spec.env)
for failure in failures:
    print(failure)                    # a module that would not import
```

Modules whose names start with an underscore are skipped by `discover`, so
shared helpers and vendored code can go in them.

### Running with oprunner 

```python
from oprunner import run

blurred = run(gaussian, image=image, sigma=2.0)  # a shared default runner
```

### Defining your own

Below we show how to use a toy runner, a real runner would be more complex

A runner needs a `run` and a `close`. It doesn't have to inherit from `Runner`,
it just needs the methods.

```python
from opspec.runner import Runner


class ToyRunner:
    """Calls the op right here: no environments, no looping."""

    def run(self, fn, args=None, *, axes=None, plans=None, position=None,
            on_progress=None, on_start=None, **kwargs):
        return fn(**(args or {}), **kwargs)  # ignores the extras

    def close(self):
        pass  # nothing to stop


runner = ToyRunner()
isinstance(runner, Runner)  # True, without inheriting from Runner
blurred = runner.run(gaussian, image=image, sigma=2.0)
```
