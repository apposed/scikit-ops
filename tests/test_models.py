"""Which Cellpose a model is for, from its name or its file.

Host-only: no environment, no torch, no download. The checkpoints here are
built by hand -- a torch save file is a zip holding a pickled state dict, and
``cellpose_flavor`` reads only the key names out of it, so a few hundred bytes
stand in for the real 600 MB one.

The bug worth catching cheaply is a model routed to the wrong op, which fails
deep inside torch with an error about unexpected keys and says nothing about
the actual mistake.
"""

from __future__ import annotations

import pickle
import zipfile

import pytest

from skop.models import (
    BUILTIN_MODELS,
    MONAI_UNET,
    CellposeFlavor,
    cellpose_flavor,
    monai_unet_config,
)

# Real key names, trimmed. CPSAM's backbone is a ViT and lives under
# `encoder.`; CPnet is a U-Net of `downsample`/`upsample` blocks.
CPSAM_KEYS = [
    "encoder.pos_embed",
    "encoder.patch_embed.proj.weight",
    "encoder.blocks.0.attn.qkv.weight",
    "diam_mean",
    "diam_labels",
]
CPNET_KEYS = [
    "downsample.down.res_down_0.conv.conv_0.0.weight",
    "upsample.up.res_up_0.conv.conv_0.0.weight",
    "output.2.weight",
    "diam_mean",
    "diam_labels",
]


def checkpoint(tmp_path, filename, keys, root="my_model"):
    """A torch-shaped zip: one pickled state dict under an arbitrary root.

    ``root`` is whatever the model was called when it was saved, which is why
    the entry is found by suffix rather than by name.
    """
    path = tmp_path / filename
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{root}/data.pkl", pickle.dumps(dict.fromkeys(keys, 0)))
    return path


@pytest.mark.parametrize(
    ("name", "flavor"),
    [
        ("cpsam", CellposeFlavor.cellpose4),
        ("cyto3", CellposeFlavor.cellpose3),
        ("nuclei", CellposeFlavor.cellpose3),
        ("cyto2", CellposeFlavor.cellpose3),
        ("CP", CellposeFlavor.cellpose3),
    ],
)
def test_builtin_names(name, flavor):
    assert cellpose_flavor(name) is flavor


def test_no_builtin_name_belongs_to_both_versions():
    # What makes a name enough to settle the version: Cellpose 4 replaced the
    # zoo rather than adding to it, so the two lists do not overlap. It grew
    # from one model to four in 4.2 without breaking that.
    four = {n for n, f in BUILTIN_MODELS.items() if f is CellposeFlavor.cellpose4}
    three = {n for n, f in BUILTIN_MODELS.items() if f is CellposeFlavor.cellpose3}
    assert four and three
    assert not four & three


def test_unknown_name_is_reported_as_such():
    with pytest.raises(ValueError, match="neither a built-in"):
        cellpose_flavor("cyto99")


def test_sam_checkpoint(tmp_path):
    path = checkpoint(tmp_path, "mine", CPSAM_KEYS)
    assert cellpose_flavor(path) is CellposeFlavor.cellpose4


def test_cpnet_checkpoint(tmp_path):
    path = checkpoint(tmp_path, "mine", CPNET_KEYS, root="trained_2024_10_11")
    assert cellpose_flavor(path) is CellposeFlavor.cellpose3


def test_diameter_keys_alone_decide_nothing(tmp_path):
    # diam_mean and diam_labels are in both architectures. They are the keys
    # you reach for first and the ones that cannot answer the question.
    path = checkpoint(tmp_path, "mine", ["diam_mean", "diam_labels"])
    with pytest.raises(ValueError, match="not a recognized"):
        cellpose_flavor(path)


def test_missing_file(tmp_path):
    with pytest.raises(ValueError, match="neither a built-in"):
        cellpose_flavor(tmp_path / "absent")


def test_not_a_checkpoint(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("this is not a model")
    with pytest.raises(ValueError, match="not a torch checkpoint"):
        cellpose_flavor(path)


def test_zip_without_a_state_dict(tmp_path):
    path = tmp_path / "archive.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("readme.txt", "no state dict here")
    with pytest.raises(ValueError, match="not a torch checkpoint"):
        cellpose_flavor(path)


def test_a_name_beats_a_file_of_that_name(tmp_path, monkeypatch):
    # Documented precedence: a plain string is a built-in first. Someone whose
    # working directory happens to hold a file called `cyto3` still gets the
    # built-in, and spells it as a Path when they mean the file.
    path = checkpoint(tmp_path, "cyto3", CPSAM_KEYS)
    monkeypatch.chdir(tmp_path)

    assert cellpose_flavor("cyto3") is CellposeFlavor.cellpose3  # the built-in
    assert cellpose_flavor(path) is CellposeFlavor.cellpose4  # the file


# MONAI UNet models: a state dict whose .json says what it is, or an older
# whole pickled network, recognised by the class path in its pickle.


def legacy_unet(tmp_path, filename="old.pth"):
    """A torch-shaped zip whose pickle names a MONAI network class."""
    path = tmp_path / filename
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "old/data.pkl", b"\x80\x02cmonai.networks.nets.unet\nUNet\nq\x00."
        )
    return path


def test_monai_state_dict_is_read_from_its_json(tmp_path):
    path = checkpoint(tmp_path, "vessels.pth", ["model.0.conv.unit0.conv.weight"])
    (tmp_path / "vessels.json").write_text(
        '{"format": "monai_unet", "spatial_dims": 2, "in_channels": 1}'
    )
    config = monai_unet_config(path)
    assert config["format"] == MONAI_UNET
    assert config["spatial_dims"] == 2
    assert "legacy" not in config


def test_monai_legacy_pickle_defaults_to_yx(tmp_path):
    config = monai_unet_config(legacy_unet(tmp_path))
    assert config["legacy"] is True
    assert config["axes"] == "YX"


def test_monai_legacy_keeps_ai_lab_json(tmp_path):
    # napari-ai-lab wrote axes and downsize beside its pickled models.
    path = legacy_unet(tmp_path)
    (tmp_path / "old.json").write_text('{"axes": "YXC", "downsize_factor": 2}')
    config = monai_unet_config(path)
    assert config["legacy"] is True
    assert config["axes"] == "YXC"
    assert config["downsize_factor"] == 2


def test_a_cellpose_model_is_not_monai(tmp_path):
    path = checkpoint(tmp_path, "mine", CPSAM_KEYS)
    with pytest.raises(ValueError, match="not a MONAI UNet"):
        monai_unet_config(path)


def test_a_monai_model_is_not_cellpose(tmp_path):
    with pytest.raises(ValueError, match="not a recognized"):
        cellpose_flavor(legacy_unet(tmp_path))


def test_monai_history_csv_is_not_a_model(tmp_path):
    path = tmp_path / "vessels_history.csv"
    path.write_text("epoch,loss\n1,0.5\n")
    with pytest.raises(ValueError, match="not a MONAI UNet"):
        monai_unet_config(path)
