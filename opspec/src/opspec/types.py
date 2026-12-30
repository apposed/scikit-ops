"""This file contains Roles, the Array protocol, and role aliases for op parameters.

A role is the meaning of an array: ie an image, a label, a box, a shape etc.

An op parameter states its role and its array type in one annotation, for example
``ImageOf[np.ndarray]`` or ``LabelsOf[Array]``.

"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Any, Protocol, TypeVar, runtime_checkable

# Public names of this module, defined below.
__all__ = [
    "DTYPE_NAMES",
    "Array",
    "BoxesOf",
    "Direction",
    "Dtype",
    "ImageOf",
    "LabelsOf",
    "MasksOf",
    "Mut",
    "Out",
    "PointsOf",
    "Role",
    "ShapesOf",
    "SurfaceOf",
    "TracksOf",
    "VectorsOf",
]


class Role(Enum):
    """A role describes a value's meaning to a user or application.

    For example, images and labels are both arrays, but a host application like Napari renders them
    differently and a user interprets them differently.

    We can use a role when annotating a type hint ie ``Annotated[T, Role.<name>]``

    For example in an op that takes an numpy array that represents an image and returns a numpy array that represents labels, we can write:

        @op
        def threshold(
            image: Annotated[np.ndarray, Role.image],
        ) -> Annotated[np.ndarray, Role.labels]: ...

    A host reads ``Role.labels`` and can show the result as a segmentation, not
    a grey scale image.
    """

    boxes = "boxes"
    image = "image"
    labels = "labels"
    masks = "masks"
    points = "points"
    shapes = "shapes"
    surface = "surface"
    tracks = "tracks"
    vectors = "vectors"


class Category(str, Enum):
    """Blessed names for what kind of work an op does: ``@op(category=...)``.

    The first nine are napari's Layers menu groups; the last three are what
    ops need that napari doesn't have. Any string works as a category; these
    make it easy to match one. A str, so ``Category.segment == "segment"``.
    See design 0006.
    """

    filter = "filter"
    transform = "transform"
    measure = "measure"
    register = "register"
    project = "project"
    segment = "segment"
    track = "track"
    classify = "classify"
    annotate = "annotate"
    detect = "detect"
    train = "train"
    generate = "generate"


# The Array protocol (could be replaced with a community protocol if one exists).
@runtime_checkable
class Array(Protocol):
    """Anything array-shaped,

    Use for an op that does not use  specific functionality from numpy/cupy etc.

    (If an op does use a specific array library, it should take that type directly, e.g. ``np.ndarray`` or ``cp.ndarray``.)

    Array subset of the Python array API standard. numpy, cupy, dask, zarr and
    xarray all satisfy it.

    So we can use numpy for an Array, but not Array for a numpy array.

    We purposely don't support ``__array__``, because converting an Array to
    numpy is the runner's job.


    This is what an op uses. A host may have its own protocol, as napari
    does with ``LayerDataProtocol``.

    Todo: consider reusing a community array protocol.
    """

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> Any: ...

    @property
    def ndim(self) -> int: ...

    @property
    def size(self) -> int: ...

    def __getitem__(self, key: Any) -> Any: ...


# Below we define several templated alias shortcuts so ops can succinctly declare their parameters. For example, instead of writing
# ```
# def op(image: Annotated[np.ndarray, Role.image]) -> Annotated[np.ndarray, Role.labels]:
# ```
# an op can write:
# ```
# def op(image: ImageOf[np.ndarray]) -> LabelsOf[np.ndarray]:
# ```
# The aliases take the array type as a parameter, so an op can say which
# array types it accepts:
#
#     ImageOf[np.ndarray]    numpy only
#     ImageOf[cp.ndarray]    cupy only
#     ImageOf[Array]         any array that satisfies the Array protocol

# generic type placeholder for the array type, e.g. np.ndarray, cp.ndarray, or Array
A = TypeVar("A")

#: An intensity image.
ImageOf = Annotated[A, Role.image]

#: A label image: each object is one integer value, and 0 is background.
LabelsOf = Annotated[A, Role.labels]

#: A stack of binary masks, (N, Y, X), one object per plane. Unlike labels,
#: masks may overlap.
MasksOf = Annotated[A, Role.masks]

#: Axis-aligned bounding boxes, (N, 4): [min_y, min_x, max_y, max_x].
BoxesOf = Annotated[A, Role.boxes]

#: Point coordinates, (N, D), in the image's axis order.
PointsOf = Annotated[A, Role.points]

#: Freeform shapes: polygons, lines, paths.
ShapesOf = Annotated[A, Role.shapes]

#: A mesh: vertices, faces and values.
SurfaceOf = Annotated[A, Role.surface]

#: Trajectories, (N, D + 2): track ID, time, then coordinates.
TracksOf = Annotated[A, Role.tracks]

#: Displacements, (N, 2, D): a start position and a direction.
VectorsOf = Annotated[A, Role.vectors]


# -- dtypes: the number type of an array ---------------------------

# The dtype names Dtype accepts: numpy's, which the array API standard and
# most array libraries also use. Listed here because opspec doesn't depend
# on numpy. ITEMSIZE is bytes per element, for memory accounting.
ITEMSIZE = {
    **dict.fromkeys(("bool", "int8", "uint8"), 1),
    **dict.fromkeys(("int16", "uint16", "float16"), 2),
    **dict.fromkeys(("int32", "uint32", "float32"), 4),
    **dict.fromkeys(("int64", "uint64", "float64", "complex64"), 8),
    "complex128": 16,
}
DTYPE_NAMES = frozenset(ITEMSIZE)


@dataclass(frozen=True, init=False)
class Dtype:
    """dtypes for an op

    Dtype("uint8", "uint16")  # either of these
    Dtype("float32")          # only float32

    """

    names: tuple[str, ...]

    def __init__(self, *names: str) -> None:
        if not names:
            raise ValueError("Dtype needs at least one dtype, as Dtype('uint8')")
        unknown = [name for name in names if name not in DTYPE_NAMES]
        if unknown:
            raise ValueError(
                f"Unknown dtype {unknown[0]!r}; use numpy's names, such as "
                "'uint8', 'uint16' or 'float32'"
            )
        object.__setattr__(self, "names", tuple(names))

    def __repr__(self) -> str:
        return f"Dtype({', '.join(repr(name) for name in self.names)})"


# -- directions: defines OUT and MUT for input/outputs that the caller needs to allocate--------
class Direction(Enum):
    """``OUT`` the caller allocates it and the op fills it;
    ``MUT`` is an input the op changes in place.
    """

    OUT = "Out"
    MUT = "Mut"


def _annotate(item: Any, marker: Direction) -> Any:
    """``Out[X, extra]`` as ``Annotated[X, marker, extra]``."""
    parts = item if isinstance(item, tuple) else (item,)
    return Annotated[(parts[0], marker, *parts[1:])]


class Out:
    """Mark a parameter as an output buffer the caller allocates.

    ``labels: Out[np.ndarray]`` declares a computer-form op. A host doesn't
    ask the user for the buffer; it allocates it and reads it back.
    """

    def __class_getitem__(cls, item: Any) -> Any:
        return _annotate(item, Direction.OUT)


class Mut:
    """Mark a parameter as mutated in place, declaring an inplace-form op."""

    def __class_getitem__(cls, item: Any) -> Any:
        return _annotate(item, Direction.MUT)
