"""Train a MONAI UNet for semantic segmentation, on sparse labels or full ones.

Paths in, a path out, like every training op (design 0011). The model is
``<name>.pth`` (state dict) beside ``<name>.json`` (architecture), which
``skop.ops.segment.monai_unet`` reads back.

Sparse labels: 0 is unlabelled and ignored, 1 is background, 2.. the classes.
2D or 3D patches (``spatial_dims``); the .json records which.
"""

from __future__ import annotations

from typing import Annotated

from opspec.op import op
from opspec.runtime import progress

from ._util import write_history


@op(env="pytorch")
def train_monai_unet(
    images: list[str],
    labels: list[str],
    model_dir: str,
    name: str = "monai_unet",
    initial_model: str = "",
    spatial_dims: Annotated[int, {"widget_type": "SpinBox", "min": 2, "max": 3}] = 2,
    sparse: bool = True,
    num_classes: Annotated[int, {"widget_type": "SpinBox", "min": 0, "max": 255}] = 0,
    class_weights: list[float] | None = None,
    depth: Annotated[int, {"widget_type": "SpinBox", "min": 1, "max": 8}] = 5,
    features: Annotated[int, {"widget_type": "SpinBox", "min": 4, "max": 256}] = 32,
    dropout: float = 0.2,
    epochs: Annotated[int, {"widget_type": "SpinBox", "min": 1, "max": 5000}] = 100,
    learning_rate: float = 1e-4,
    batch_size: Annotated[int, {"widget_type": "SpinBox", "min": 1, "max": 64}] = 8,
    downsize_factor: Annotated[
        int, {"widget_type": "SpinBox", "min": 1, "max": 16}
    ] = 1,
    normalize: bool = False,
    val_size: Annotated[int, {"widget_type": "SpinBox", "min": 0, "max": 100}] = 2,
    save_interval: Annotated[
        int, {"widget_type": "SpinBox", "min": 0, "max": 1000}
    ] = 0,
    dataset_id: str = "",
    use_gpu: bool = True,
    val_images: list[str] | None = None,
    val_labels: list[str] | None = None,
) -> str:
    """Train a 2D or 3D MONAI UNet and write it to disk.

    Args:
        images: Paths to the input patches, (Y, X) or (Z, Y, X), with RGB
            last if colour.
        labels: Paths to the label patches, matched to ``images`` by position.
        model_dir: Directory to write the model into.
        name: Model name; written as ``<name>.pth`` and ``<name>.json``.
        initial_model: A ``.pth`` to continue from; it brings its own
            architecture, and the depth/features/dropout here are ignored.
            The same path as the output continues its history too.
        spatial_dims: 2 for planes, 3 for volumes.
        sparse: 0 in a label means unlabelled, and is left out of the loss.
        num_classes: Output classes. 0 counts them from the labels: the
            highest label if sparse, one more if not.
        class_weights: Loss weight per class, in label order. Missing
            entries are 1. Raise a rare class's weight to stop it vanishing.
        depth: Levels in the UNet. Patches must be at least 2**depth across,
            in Z too for 3D.
        features: Channels at the first level; doubled at each level after.
        dropout: Dropout probability.
        epochs: Passes over the training set.
        learning_rate: Adam's learning rate.
        batch_size: Patches per step.
        downsize_factor: Shrink patches this much in Y and X before training.
            Recorded, so the segment op shrinks images the same way.
        normalize: Percentile-normalize each patch. Off by default: patches
            from napari-ai-lab are normalized when they are written.
        val_size: Pairs held out from the end for validation. 0 for none.
            Ignored when ``val_images`` are given.
        save_interval: Save a ``<name>_checkpoint.pth`` every this many
            epochs. 0 for none.
        dataset_id: Label for the training data, recorded in the history.
        val_images: Validation patches, e.g. from validation label boxes,
            used instead of holding ``val_size`` training pairs back.
        val_labels: Their labels, matched by position.
        use_gpu: Use the GPU when there is one.

    Returns:
        Path of the ``.pth``. ``<name>_history.csv`` beside it holds the
        loss per epoch.
    """
    from pathlib import Path

    import numpy as np
    import torch
    import torch.nn.functional as F
    from tifffile import imread
    from torch.utils.data import DataLoader, TensorDataset

    from .._monai import build_unet, load_model, prepare, save_model, unet_config

    if val_images:
        if len(val_images) != len(val_labels or []):
            raise ValueError(
                f"{len(val_images)} validation images and "
                f"{len(val_labels or [])} validation labels."
            )
        # Appended, so the existing hold-out-from-the-end takes exactly them.
        images = [*images, *val_images]
        labels = [*labels, *val_labels]
        val_size = len(val_images)
    if len(images) != len(labels):
        raise ValueError(
            f"{len(images)} images and {len(labels)} labels: the lists must "
            "be the same length."
        )
    if len(images) <= val_size:
        raise ValueError(
            f"{len(images)} pairs is not enough to hold {val_size} back for "
            "validation and still train on the rest."
        )

    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")

    # Read; keep the pairs the size of the first, as a batch needs.
    progress(f"Reading {len(images)} pairs", 0, len(images))
    X, Y, skipped = [], [], 0
    for i, (image_path, label_path) in enumerate(zip(images, labels)):
        x = prepare(imread(image_path), None, normalize, spatial_dims)
        y = np.asarray(imread(label_path)).astype(np.int64)
        if y.shape != x.shape[1:]:
            raise ValueError(f"{label_path} is {y.shape}; its image is {x.shape[1:]}")
        if X and x.shape != X[0].shape:
            skipped += 1
        else:
            X.append(x)
            Y.append(y)
        progress(current=i + 1)
    if skipped:
        progress(f"Skipped {skipped} pairs not the size of the first, {X[0].shape}")

    X = torch.from_numpy(np.stack(X))
    Y = torch.from_numpy(np.stack(Y))[:, None]
    if downsize_factor != 1:
        size = (
            *X.shape[2:-2],
            X.shape[-2] // downsize_factor,
            X.shape[-1] // downsize_factor,
        )
        X = F.interpolate(X, size=size, mode="area")
        Y = F.interpolate(Y.float(), size=size, mode="nearest").long()
    Y = Y[:, 0]

    top = int(Y.max())
    if sparse:
        Y = Y - 1  # 0 (unlabelled) becomes -1, which the loss ignores
    n_classes = num_classes or (top if sparse else top + 1)
    if n_classes < 2:
        raise ValueError(
            f"The labels hold {n_classes} class. Label background and at "
            "least one other class."
        )

    smallest = min(X.shape[2:])
    if smallest < 2**depth:
        raise ValueError(
            f"Patches are {tuple(X.shape[2:])}; a depth-{depth} UNet needs at "
            f"least {2**depth} on every axis. Lower the depth or use bigger patches."
        )

    in_channels = X.shape[1]
    if initial_model:
        net, config = load_model(initial_model, device)
        if config.get("legacy"):
            raise ValueError(
                f"{initial_model} is an older pickled network. Continue from "
                "a model this op wrote."
            )
        if config["spatial_dims"] != spatial_dims:
            raise ValueError(
                f"{initial_model} is a {config['spatial_dims']}D model; the "
                f"patches are {spatial_dims}D."
            )
        if (config["in_channels"], config["out_channels"]) != (in_channels, n_classes):
            raise ValueError(
                f"{initial_model} takes {config['in_channels']} channels to "
                f"{config['out_channels']} classes; the patches give "
                f"{in_channels} to {n_classes}."
            )
    else:
        config = unet_config(
            in_channels, n_classes, depth, features, dropout, spatial_dims
        )
        net = build_unet(config).to(device)
    config = {
        **config,
        "axes": ("YX" if spatial_dims == 2 else "ZYX")
        + ("" if in_channels == 1 else "C"),
        "sparse": sparse,
        "downsize_factor": downsize_factor,
    }

    n_val = val_size
    train_set = TensorDataset(X[: len(X) - n_val], Y[: len(Y) - n_val])
    val_set = TensorDataset(X[len(X) - n_val :], Y[len(Y) - n_val :]) if n_val else None
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size) if val_set else None

    weights = None
    if class_weights:
        if len(class_weights) > n_classes:
            raise ValueError(
                f"{len(class_weights)} class weights for {n_classes} classes."
            )
        weights = torch.ones(n_classes)
        weights[: len(class_weights)] = torch.tensor(class_weights, dtype=torch.float32)
        weights = weights.to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=-1)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)

    Path(model_dir).mkdir(parents=True, exist_ok=True)
    model_path = Path(model_dir) / f"{name}.pth"

    progress(
        f"Training {name}: {len(train_set)} train, {n_val} val, {n_classes} "
        f"classes, {epochs} epochs",
        0,
        epochs,
    )
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        for feature, label in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(net(feature.to(device)), label.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item()
        loss_value = total / len(train_loader)

        val_value = float("nan")
        if val_loader is not None:
            net.eval()
            with torch.no_grad():
                val_total = sum(
                    loss_fn(net(feature.to(device)), label.to(device)).item()
                    for feature, label in val_loader
                )
            val_value = val_total / len(val_loader)

        history.append((epoch, loss_value, val_value))
        progress(
            f"Epoch {epoch}/{epochs} â€” loss {loss_value:.4f}, "
            f"val_loss {val_value:.4f}",
            epoch,
            epochs,
        )
        if save_interval and epoch % save_interval == 0 and epoch < epochs:
            save_model(net, config, model_path.with_name(f"{name}_checkpoint.pth"))

    save_model(net, config, model_path)
    # Whole pickled network too, for one-line loading outside scikit-ops:
    # torch.load("<name>_full.pth", weights_only=False).
    torch.save(net, model_path.with_name(f"{name}_full.pth"))
    # Suffix dropped, so the history is <name>_history.csv; both sides
    # dropped, so continuing the same model still continues its curve.
    write_history(
        model_path.with_suffix(""),
        history,
        name,
        dataset_id,
        str(Path(initial_model).with_suffix("")) if initial_model else "",
    )
    return str(model_path)
