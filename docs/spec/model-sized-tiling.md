# Spec — tiling sized by a model

**Status:** built and tried on vessels_ds2, 2026-12-18. Not committed. Update as things are tried.

## Why

- `segment/monai_unet`, 3D model, whole volume (395×1540×1434): out of memory
  sending the result back. The worker held 41 GB.
- The op has no tiling hints, so the runner sends it the whole volume.

## Deconvolution now

```python
_OVERLAP = Overlap(param="psf", of="shape", scale=0.5, only_if="noncirc", otherwise=10)
_PAD = Overlap(param="psf", of="shape", scale=0.5, only_if="noncirc")

@op(
    env="skimage",
    tile=("image", "mask"),
    split=("y", "x"),
    overlap=_OVERLAP,                       # half the psf argument's shape
    peak_memory=PeakMemory(10, "float64"),  # 10 × the padded tile
    pad=_PAD,                               # half the psf: grows the tile
    merge="blend",
)
def richardson_lucy(image, psf, num_iters=10, noncirc=False, mask=None): ...
```

- The host evaluates these formulas and plans tiles before sending anything.
- The PSF is an array argument, so the host has it.

## UNet, proposed

```python
@op(env="pytorch")
def monai_unet_size(model: Path) -> dict:
    """{"halo": pixels, "bytes_per_voxel": n}, worked out from the loaded network."""

@op(
    env="pytorch",
    tile="image",
    sizing="skop.ops.segment.monai_unet:monai_unet_size",  # an op, by name
    merge="blend",
)
def monai_unet(image, model, tile_size=1024, tile_size_z=64, ...): ...
```

- The model is a path. What sizes the tiles is inside the `.pth`, and reading
  it needs torch, which the host does not have.
- So a sizing op in the same environment reads it. The host calls it, gets
  halo and bytes per voxel, plans the tiles, then sends them.
- About a second, against minutes to hours of tiled prediction.
- The decorator holds a name, not code: any host can call it, Fiji included.
- Works for any model the op can load: state dict, old pickled networks, and
  later Cellpose or StarDist.

## Sizing op: worked out, not measured

From the loaded network, no image through it (`skop.ops._monai.unet_size`):

- **Halo:** 1/8 of the op's window, as MONAI overlaps its own windows. A deep
  UNet's receptive field is hundreds of pixels; MONAI does not use it either.
- **Layer memory:** every conv's output, from a pass on torch's meta device,
  for one window: `fixed`.
- **Bytes per voxel:** what stays for the whole tile: input, one map per
  class, MONAI's weight map, the argmax.
- Not counted: PyTorch and cuDNN overhead, MONAI's sliding-window buffers
  (full output, weight map). If tiles still run out of memory: a safety
  factor, or measure on one small tile.

## opspec

- New: `sizing=` on `@op`, the name of an op that returns halo and bytes per
  voxel for a call's arguments. Used instead of `overlap` and `peak_memory`.

## Also

- napari-ai-lab normalizes the whole volume to float32 before sending it
  (`MonaiUNetSkopSegmenter._run`). Pass the percentiles; normalize per tile.

## Tried

2026-12-18, Windows, RTX 3090 (24 GB), WDDM driver 610.62. `vessels_ds2`
(395×1540×1434), model `kj.pth` (3D, depth 5, 3 classes), tile_size 1024.

- **Halo from the layers: wrong.** Walking `modules()` in order gave 5737 px:
  MONAI's residual units have a strided conv on the skip path too, so strides
  counted twice. Now 1/8 of the op's window, as MONAI overlaps its own
  windows (128 px at 1024).
- **Layer memory: meta device.** A pass on torch's meta device gives every
  conv's output shape, no data. 3D window 64×1024×1024: 7.4 GB; 256: 0.5 GB.
  2D model: 0.3 GB.
- **Whole volume: runs.** 4 tiles, 48 s, classes 1–3. Before: out of memory.
- **But memory is higher than planned.** Tile 1 (395×898×845), measured in
  the worker:
  - GPU allocated 15.2 GB; estimate 14.1 GB. Close.
  - GPU reserved 23.3 GB: PyTorch's cache, about 1.5× allocated.
  - Worker RAM 1.2 → 28.2 GB peak, 26 GB after the op returned.
- **Why the RAM:** on this WDDM driver, GPU memory is also charged to the
  process's RAM commit, 1:1. 10 GB on the GPU raised the worker by 10.5 GB,
  20 GB by 20 GB; freed with `torch.cuda.empty_cache()`. The cache is kept
  between calls, so a long-lived worker holds it: the 41 GB above.

Fixed, same day:

1. `torch.cuda.empty_cache()` at the end of the op.
2. GPU memory sized for reserved: `RESERVED = 1.5` in `_monai.py`.
3. On Windows, `default_budget` takes the smaller of free GPU memory and free
   commit (`oprunner._tiling._commit_free`). The RAM budget counts commit too.

Whole volume again: 16 tiles, 81 s, classes 1–3. GPU peak 19.9 GB of 24.
Worker peak 22.0 GB (mostly the GPU's charge to commit), **2.0 GB after the
run**. Seams between tiles not looked at yet.

**Low memory ran away.** With AI Lab open (16 GB of commit) the budget was
12–13 GB against an 11.1 GB fixed cost: halving gave 1024 tiles, ~40 min.
Halving below MONAI's window saves nothing; MONAI pads a tile up to it.

- Tried a floor, `min_tile` = window − 2 × halo, with the halo per axis,
  1/8 of the window: (8, 128, 128). **Worse:** 8 in Z left seams and a
  choppy result in AI Lab. A floor of half a window then forbade the Y/X
  cuts that worked and cut Z instead: 32 tiles. Both removed.
- **Now:** the old halving, halo 128 on every axis, and a limit:
  `max_tiles` = 64 from the sizing op. More, and the run stops before
  starting: "Not enough memory: this would need 128 tiles, more than 64.
  Lower tile_size or tile_size_z, or close other programs."
- ×1.5 on the fixed cost only: 24 B/voxel, not 36.
- Plans for vessels_ds2, tile_size 1024: 20 GB → 4 tiles (all of Z),
  18 GB → 8, 16 GB → 16, 13 GB → 128: error.

**Normalize per tile.** AI Lab sends uint16 plus the whole image's
percentiles (`norm_low`, `norm_high`, `norm_clip`); the op scales each tile.
Same class at every voxel as the old float copy (128×512×512 crop).

Whole volume, AI Lab closed: 4 tiles, 42 s, classes 1–3. Host 7.7 GB (was
10.6), GPU 20.6 GB, worker 23.6 GB peak, 2.0 GB after.

## Next

- Label, train and predict cycles on vessels_ds2: does tiling hurt the
  result? Compare tiled with one tile where it fits; look at the seams.
