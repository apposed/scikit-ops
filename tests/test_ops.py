"""Every op in the collection, checked without any of their dependencies.

These tests are the discovery-as-enforcement rule in action: they run in the
host environment, which has numpy and nothing else an op needs. An op that
imports its heavy dependencies at module scope fails here, loudly, rather
than mysteriously at run time.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import oprunner
from opspec.op import OpSpec, Role, is_op

SPECS, FAILURES = oprunner.discover()
BY_NAME = {s.name: s for s in SPECS}


def names(spec):
    """An op's output names, in order."""
    return tuple(o.name for o in spec.outputs)


def test_every_op_module_imports():
    assert FAILURES == [], "\n".join(str(f) for f in FAILURES)


def test_collection_is_not_empty():
    assert len(SPECS) >= 15


WORKFLOWS = [s for s in SPECS if s.is_workflow]
LEAVES = [s for s in SPECS if not s.is_workflow]


@pytest.mark.parametrize("spec", LEAVES, ids=lambda s: s.name)
def test_op_declares_a_known_environment(spec):
    runner = oprunner.Runner()
    # Raises FileNotFoundError, listing what does exist, if the env is absent.
    assert runner.env_config(spec.env).exists()


def test_there_are_workflows():
    assert WORKFLOWS, "expected at least one op with no environment"


@pytest.mark.parametrize("spec", WORKFLOWS, ids=lambda s: s.name)
def test_workflow_choosers_have_choices(spec):
    """Every op-valued parameter of a workflow offers a curated list.

    A bare ``Callable`` parameter is legal but unrenderable: a front end has
    nothing to put in the combo box, so it would be hidden and stuck on its
    default. Catching it here is cheaper than noticing in napari.
    """
    from collections.abc import Callable

    bare = [p.name for p in spec.inputs if p.type is Callable and p.choices is None]
    assert bare == [], f"{spec.name} has op params with no Choices: {bare}"


@pytest.mark.parametrize("spec", WORKFLOWS, ids=lambda s: s.name)
def test_workflow_bindings_name_real_parameters(spec):
    """What a stage says it binds must exist on every op it offers.

    This is the check that keeps two stages from both asking for the image:
    the binding is declared, so a typo in it would silently put the widget
    back rather than fail. Every choice is checked, not just the default,
    because a binding that holds for one is meaningless if it misses another.
    """
    for param in spec.inputs:
        if param.params_for is None:
            continue
        chooser = next(p for p in spec.inputs if p.name == param.params_for.chooser)
        for label, fn in chooser.choices.options:
            names = {p.name for p in OpSpec.from_op(fn).inputs}
            missing = sorted(set(param.params_for.binds) - names)
            assert not missing, (
                f"{spec.name}.{param.name} binds {missing}, "
                f"which {label} ({fn.__name__}) does not take"
            )


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_op_params_are_fully_annotated(spec):
    import inspect

    unannotated = [p.name for p in spec.params if p.type is inspect.Parameter.empty]
    assert unannotated == [], f"{spec.name} has unannotated params: {unannotated}"


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_op_declares_outputs(spec):
    assert spec.outputs, f"{spec.name} declares no outputs"


def test_stardist_ops_share_one_environment():
    # The payoff of named environments: one TensorFlow build, several ops.
    assert BY_NAME["skop.ops.segment.stardist2d:stardist2d_fluo"].env == "stardist-tf"
    assert BY_NAME["skop.ops.segment.stardist2d:stardist2d_he"].env == "stardist-tf"
    assert BY_NAME["skop.ops.segment.starfun3d:segment_nuclei"].env == "stardist-tf"


def test_the_two_stardist_models_differ_in_what_they_consume():
    # Why they are two ops: H&E is trained on stain colour and always needs a
    # channel axis, where the fluorescence model collapses one if given it.
    fluo = BY_NAME["skop.ops.segment.stardist2d:stardist2d_fluo"]
    he = BY_NAME["skop.ops.segment.stardist2d:stardist2d_he"]
    assert next(p for p in fluo.params if p.name == "image").axes.optional == {"c"}
    assert next(p for p in he.params if p.name == "image").axes.optional == frozenset()


def test_stardist_normalization_survives_a_mostly_empty_image():
    # csbdeep divides by (hi - lo + 1e-20): with both percentiles 0 and a few
    # bright pixels, those reach ~1e22, and StarDist's NMS aborts the worker.
    from skop.ops.segment.stardist2d import _normalize

    image = np.zeros((100, 100), dtype=np.uint8)
    image[40:45, 40:45] = 255
    out = _normalize(image, 1.0, 99.8)
    assert out.min() == 0.0 and out.max() == 1.0


def test_stardist_normalization_uses_percentiles_when_they_differ():
    from skop.ops.segment.stardist2d import _normalize

    image = np.arange(1000, dtype=np.float32)
    out = _normalize(image, 1.0, 99.0)
    assert out[10] == pytest.approx(0.0, abs=1e-3)
    assert out[989] == pytest.approx(1.0, abs=1e-3)


def test_stardist_normalization_of_a_blank_image_is_none():
    from skop.ops.segment.stardist2d import _normalize

    assert _normalize(np.full((10, 10), 7, dtype=np.uint8), 1.0, 99.8) is None


def test_stardist_normalization_rejects_crossed_percentiles():
    from skop.ops.segment.stardist2d import _normalize

    with pytest.raises(ValueError):
        _normalize(np.zeros((4, 4)), 99.8, 1.0)


def test_enum_params_carry_their_choices():
    spec = BY_NAME["skop.ops.segment.starfun3d:segment_nuclei"]
    model = next(p for p in spec.params if p.name == "model")
    assert [m.value for m in model.type] == ["confocal", "sospim", "spinning"]


def test_unseg_reports_counts_alongside_masks():
    spec = BY_NAME["skop.ops.segment.unseg:unseg"]
    assert names(spec) == ("nuclei", "cells", "n_nuclei", "n_cells")


def test_starfun3d_returns_labels_and_points():
    spec = BY_NAME["skop.ops.segment.starfun3d:segment_nuclei"]
    assert names(spec) == ("labels", "points")


def test_deconvolution_backends_differ_only_in_environment():
    # The reason there are two ops rather than one with a backend argument:
    # @op(env=...) is fixed per function. Their signatures must stay identical,
    # so that choosing a backend is choosing on speed alone.
    cpu = BY_NAME["skop.ops.deconvolve.richardson_lucy:richardson_lucy"]
    gpu = BY_NAME["skop.ops.deconvolve.richardson_lucy_cupy:richardson_lucy_cupy"]
    ocl = BY_NAME[
        "skop.ops.deconvolve.richardson_lucy_clij2fft:richardson_lucy_clij2fft"
    ]

    assert cpu.env == "skimage"
    assert gpu.env == "cupy"
    assert ocl.env == "clij2fft"
    for other in (gpu, ocl):
        assert [(p.name, p.type, p.default) for p in cpu.params] == [
            (p.name, p.type, p.default) for p in other.params
        ]
        assert cpu.return_type is other.return_type


def test_box_detectors_are_substitutable():
    # The property a workflow depends on when it offers a choice of detector:
    # same outputs, same shared parameters, same return type. Only the
    # environment and the model-specific extras differ.
    fastsam = BY_NAME["skop.ops.detect.fastsam:fastsam"]
    object_aware = BY_NAME["skop.ops.detect.object_aware_yolo:object_aware_yolo"]

    assert fastsam.env == "pytorch"
    assert object_aware.env == "segment-everything"
    assert names(fastsam) == names(object_aware) == ("boxes",)
    assert fastsam.return_type is object_aware.return_type

    shared = ("image", "conf", "iou", "max_det", "imgsz")
    for spec in (fastsam, object_aware):
        assert shared == tuple(p.name for p in spec.params if p.name in shared)


def test_detected_boxes_are_boxes():
    # Without the role a front end has no way to know these are rectangles
    # to draw rather than an array to display.
    from opspec.op import Role

    for name in (
        "skop.ops.detect.fastsam:fastsam",
        "skop.ops.detect.object_aware_yolo:object_aware_yolo",
    ):
        boxes = next(o for o in BY_NAME[name].outputs if o.name == "boxes")
        assert boxes.role is Role.boxes


def test_tiled_yolo_exposes_boxes_and_aligned_features():
    spec = BY_NAME["skop.ops.detect.yolo:yolo"]
    assert spec.env == "pytorch"
    assert names(spec) == ("boxes", "confidences", "classes")
    assert spec.outputs[0].role is Role.boxes
    params = {p.name: p for p in spec.params}
    assert params["object_size"].default is None
    assert params["gpu_fraction"].default == 0.9
    assert params["merge_threshold"].default == 0.5
    assert "imgsz" not in params


MASK_DETECTORS = (
    "skop.ops.mask.microsam:microsam_masks",
    "skop.ops.mask.mobilesam:mobilesam_masks",
)


@pytest.mark.parametrize("name", MASK_DETECTORS)
def test_mask_detector_takes_boxes_and_returns_masks_and_boxes(name):
    # The two-stage contract: what a box detector returns is what this
    # accepts, and what it returns says which prompts survived.
    from opspec.op import Role

    spec = BY_NAME[name]
    assert names(spec) == ("masks", "boxes")

    inputs = {p.name: p.role for p in spec.params}
    assert inputs["image"] is Role.image
    assert inputs["boxes"] is Role.boxes

    outputs = {o.name: o.role for o in spec.outputs}
    # Not Role.labels: these overlap, and a front end has to project them
    # before it can show them at all.
    assert outputs["masks"] is Role.masks
    assert outputs["boxes"] is Role.boxes


def test_mask_detectors_are_substitutable():
    # The same property the box detectors have, one stage downstream: a
    # workflow offering a choice between them gets the same call and the same
    # outputs either way, differing only in environment and in extras.
    microsam, mobilesam = (BY_NAME[name] for name in MASK_DETECTORS)

    assert microsam.env == "pytorch"
    assert mobilesam.env == "segment-everything"
    assert microsam.return_type is mobilesam.return_type

    shared = ("image", "boxes")
    for spec in (microsam, mobilesam):
        assert shared == tuple(p.name for p in spec.params if p.name in shared)
        # The shared core comes first; what differs is optional and trailing.
        for param in spec.params:
            if param.name not in shared:
                assert param.default is not inspect.Parameter.empty


def test_mask_detector_returns_nothing_without_loading_a_model():
    # Reachable on the host precisely because the empty case short-circuits
    # ahead of the micro_sam import -- which is also what keeps a workflow
    # from loading 375 MB of weights to answer no prompts.
    import numpy as np

    from ophelper import boxes, masks
    from skop.ops.mask import microsam_masks

    result = microsam_masks(np.zeros((8, 9), dtype=np.uint8), boxes.EMPTY)

    assert result.masks.shape == (0, 8, 9)
    assert result.boxes.shape == (0, 4)
    # An empty collection still projects to a blank image of the right size.
    assert masks.to_labels_2d(result.masks).shape == (8, 9)


def test_gaussian_psf_needs_no_environment_of_its_own():
    # A PSF is just numpy, so it shares the environment already there.
    assert BY_NAME["skop.ops.kernels.psf:gaussian_psf"].env == "skimage"


def test_only_the_psf_model_that_needs_torch_pays_for_it():
    # The kernels namespace spans two environments on purpose: sdeconv drags
    # in torch, and the models that do not need it must not be made to wait
    # on a multi-gigabyte install.
    assert BY_NAME["skop.ops.kernels.gibson_lanni:gibson_lanni"].env == "sdeconv"
    assert BY_NAME["skop.ops.kernels.paraxial:paraxial_psf"].env == "skimage"
    assert BY_NAME["skop.ops.kernels.paraxial:paraxial_otf"].env == "skimage"


def test_psf_models_agree_on_what_the_optics_are_called():
    # Not a shared signature -- the models genuinely know different amounts
    # about the microscope -- but where they do ask the same question they
    # have to spell it the same way, or a front end cannot carry a value from
    # one to the other and a caller has to look it up every time.
    shared = ("wavelength", "numerical_aperture")
    for name in (
        "skop.ops.kernels.paraxial:paraxial_psf",
        "skop.ops.kernels.paraxial:paraxial_otf",
        "skop.ops.kernels.gibson_lanni:gibson_lanni",
    ):
        names = {p.name for p in BY_NAME[name].params}
        assert set(shared) <= names, f"{name} is missing {set(shared) - names}"


def test_the_threshold_family_is_substitutable():
    # The property a front end depends on when it offers a menu of methods:
    # picking one is picking a method, never a different set of questions.
    from opspec.op import Role
    from skop.ops import threshold

    two_class = [
        name
        for name in dir(threshold)
        if is_op(getattr(threshold, name)) and name != "multiotsu"
    ]
    assert len(two_class) >= 7, two_class
    for name in two_class:
        spec = OpSpec.from_op(getattr(threshold, name))
        assert [(p.name, p.type, p.default) for p in spec.params] == [
            ("image", np.ndarray, inspect.Parameter.empty),
            ("invert", bool, False),
            ("label_objects", bool, True),
        ], f"{name} does not match the family's signature"
        assert spec.outputs[0].role is Role.labels


def test_every_global_threshold_takes_a_whole_stack():
    # A histogram does not care how many axes it was handed, so none of these
    # may claim an axis: that is what lets one threshold serve a volume.
    from skop.ops import threshold

    for name in dir(threshold):
        fn = getattr(threshold, name)
        if not is_op(fn):
            continue
        axes = next(p for p in OpSpec.from_op(fn).params if p.name == "image").axes
        assert axes.variadic and axes.slots == (), f"{name} claims axes {axes}"


@pytest.mark.parametrize("namespace", ["smooth", "edges", "morphology"])
def test_filters_take_an_image_and_return_one(namespace):
    # These are filters, not segmenters: whatever they compute is still
    # something to display as an image, and a front end reads that off the
    # role rather than guessing from the dtype.
    import importlib

    from opspec.op import Role

    module = importlib.import_module(f"skop.ops.{namespace}")
    ops = [
        getattr(module, name) for name in dir(module) if is_op(getattr(module, name))
    ]
    assert len(ops) >= 6, namespace
    for fn in ops:
        spec = OpSpec.from_op(fn)
        assert spec.params[0].name == "image"
        assert spec.params[0].role is Role.image
        assert len(spec.outputs) == 1
        assert spec.outputs[0].role is Role.image


def test_footprint_shapes_are_offered_as_a_choice():
    # Shared by the morphology ops and the median, so a front end that learns
    # the widget once gets it everywhere.
    from skop.ops.morphology import Footprint

    for name in (
        "skop.ops.morphology:erosion",
        "skop.ops.morphology:white_tophat",
        "skop.ops.smooth:median",
    ):
        shape = next(p for p in BY_NAME[name].params if p.name == "shape")
        assert shape.type is Footprint
        assert [m.value for m in shape.type] == ["ball", "box", "diamond"]


MICROSAM_OPS = (
    "skop.ops.segment.microsam:microsam",
    "skop.ops.train.microsam:train_microsam",
    "skop.ops.prompt.microsam:microsam_embed",
    "skop.ops.prompt.microsam:microsam_points",
)


@pytest.mark.parametrize("name", MICROSAM_OPS)
def test_microsam_ops_share_the_pytorch_environment(name):
    # Beside microsam_masks, so one micro_sam install and one model cache
    # serve automatic, prompted and box-prompted segmentation and training.
    assert BY_NAME[name].env == "pytorch"


def test_microsam_outputs():
    from opspec.op import Role

    assert BY_NAME["skop.ops.segment.microsam:microsam"].outputs[0].role is Role.labels
    points = BY_NAME["skop.ops.prompt.microsam:microsam_points"]
    assert {p.name: p.role for p in points.params}["points"] is Role.points
    assert points.outputs[0].role is Role.labels
