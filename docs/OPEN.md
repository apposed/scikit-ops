# Open items

Things known to be wrong or undecided, too small or too unresolved to deserve
their own numbered design. One heading each, newest at the top.

**Status** is one of:

- `open` — known, not yet decided what to do.
- `decided: <what>` — the call has been made, not yet built.
- `done` — built. Move the item to the *Resolved* section at the bottom with
  a one-line note on what happened, rather than deleting it.

Ask "what else to do" in any session and this file is the answer.

---

## `category` on `@op`, for Tim Monko's workflows

**Status:** decided: build — first in line, 2026-12-29. Asked in apposed/napari-skopkit#3.

- An optional `category` keyword on `@op` (`opspec/src/opspec/op.py`): filter, segment, detect,
  measure, train, transform. A GUI (skop-napari, Tim's ndev-workflows) groups ops by it, no
  hand-kept list.
- Default from the module path (`skop.ops.segment` -> "segment"), so existing ops need no change;
  adapter packages (Tim's clesperanto ops) set it. A free string, with that list recommended.

## stardist2 env: `torch.compile` fails

**Status:** open — 2026-12-28, stardist2_testing report 25.

- `fit(compile=True)`: Triton can't find `cuda.h` (not in the env). With
  `CPATH=/usr/local/cuda-12.2/include` it gets further, then "PTXAS error:
  Internal Triton PTX codegen error"; the machine's driver is 535 (CUDA 12.2),
  likely too old for the env's CUDA build. Prediction and plain training work.

## Learning-rate schedule option for the training ops

**Status:** open — 2026-12-28, from the StarDist2 bee tests.

- Cosine schedule: steps start at the set learning rate and shrink smoothly to
  near zero by the last step. StarDist2's default; TF StarDist keeps a
  constant rate, halving only after 40 epochs with no improvement.
- On the bees the same U-Net fit better in StarDist2 (training bees F1 0.92 vs
  0.80; held-out 0.60 vs 0.37). The schedule is one suspect, with StarDist2's
  `center` probability target and foreground output; not tested
  (stardist2_testing `reports/20_training_bees.md`).
- Option for `train_stardist2d` (TF, a Keras callback), Cellpose, MONAI.
- Catches: decays to zero at the set epoch count, so stopping early leaves it
  high; continuing training (AI Lab's second Train press) restarts it high.

## StarDist: training options and ray output

**Status:** decided: build — 2026-12-28. For callers that add their own pre- and post-processing
around the StarDist ops.

- `train_stardist3d` (TF): new, like `train_stardist2d` — rays (Octo level /
  golden spiral N), grid, U-Net depth, anisotropy, patch size, sparse.
- `train_stardist2`: from scratch takes rays (count, type), grid, backbone,
  anisotropy; today 96 rays, grid (1, 2, 2), `csbdeep_unet` are hard-coded.
- `stardist3d`, `stardist2_3d`: optionally return object centres and ray
  lengths, for re-rendering (e.g. ellipsoids) in the caller.

## `train_stardist2` trains 3x slower than it could: `num_workers=0`

**Status:** open — measured 2026-12-26 (tnia-python
`notebooks/imagesc/2026_12_26_stardist2_comparison/GOTCHAS.md`, gotcha 11).

- StarDist2's `fit` defaults to `num_workers=0`; the op does not set it.
- Same U-Net: 78 ms/step by default, 24 ms/step with `num_workers=4`
  (TF StarDist: 36). The 50 M generalist: 108 -> 82 ms/step.
- Pass `num_workers` (e.g. 4) to `fit`; check that DataLoader workers start
  inside the appose worker on all three platforms.

---

## Relative paths given to ops resolve in the worker's environment folder

**Status:** open — found 2026-12-26 writing napari-ai-lab's bees example.

- `runner.run(train_stardist2, images=["out/images/0000.tif", ...])` fails:
  the worker's working directory is `~/.local/share/appose/scikit-ops--<env>`.
- Examples use `Path(...).absolute()`. The runner could resolve path
  arguments on the host instead.

---

## StarDist2 with converted TF models: `peaks` not exposed

**Status:** open — measured 2026-12-26 (tnia-python
`notebooks/imagesc/2026_12_26_stardist2_comparison/results.md`).

- StarDist2's default `peaks=True` only takes local maxima of prob as
  candidates. With converted TF models at high nms (0.9, dense objects) it
  loses objects: F1 vs TF 0.66-0.81.
- `peaks=False` brings them to 0.88-0.95 (counts within 3% of TF).
- `stardist2` / `stardist2_3d` should take `peaks`, or default it off for
  converted (`config.json`) models.

---

## clij2-fft deconvolution: bump the pin when acceleration ships

**Status:** decided: move `envs/clij2fft` from `clij2-fft==0.31` to the release
with Biggs-Andrews acceleration, once it is out (found 2026-12-26).

- `richardson_lucy_clij2fft(accelerate=True)` raises on 0.31; nothing else
  changes when the pin moves (dc13b86).

## Trim the cupy (and numpy) Richardson-Lucy temporaries

**Status:** open (2026-12-28)

- The ops use about 13 copies of the padded volume (7ad1d9a); clij2-fft about
  10, because its native loop reuses a fixed set of buffers in place.
- The extra copies are temporaries: `image / reblurred` and
  `start * correction / htones` allocate full-size arrays, each floor
  (`x[x < DELTA] = DELTA`) a boolean one, and `otf_conj` is a stored spectrum.
- To try: `out=` and in-place ops, `xp.maximum(x, DELTA, out=x)`, one
  `cp.ElementwiseKernel` for each update, and a conjugate-multiply kernel
  instead of `otf_conj`. Guess: 8-9 copies. Measure (memory pool / tracemalloc)
  and update PeakMemory. tnia-python's `richardson_lucy_cp` has the same loop.

## StarDist2's partial-annotation modes (`expand`, `closing`) are not used

**Status:** open — low priority; found 2026-12-25.

- `train_stardist2(sparse=True)` covers AI Lab's convention: 0 not labelled
  becomes -1, which `fit` ignores. AI Lab's StarDist2 rows now pass it.
- StarDist2's dataset API (`StarDistDataset` + `model.fit_dataset`) adds
  `sparse_gt` options that infer background instead of needing it painted:
  - `sparse_gt_expand`: a rim around each labelled object (single objects).
  - `sparse_gt_closing`: the gaps between labelled objects (clusters).
  - `sparse_gt_mask`: a region marked as completely annotated. AI Lab's label
    boxes plus painted background already do this.
- Likely not needed: napari-ai-lab spec 0012 does the same fill in the GUI,
  previewed, before training.

---

## OpSpec wire format not written down

**Status:** open — found 2026-12-09.

- The JSON shape exists only as `describe.py`'s `to_dict`/`from_dict` plus 23 tests in `opspec/tests/test_wire.py`.
- A Fiji/Java front end needs it written down (a design doc or a JSON Schema).

## Fiji and a Python host rebuild each other's worker environments

**Status:** open — found 2026-12-23.

- Same environment names (`~/.local/share/appose/scikit-ops--pytorch`, ...),
  different recipes: Fiji's bundled ones are held at dev12 (appose 0.12), a
  Python host's come from its scikit-ops (dev13). Whichever runs second
  rebuilds the environment.
- Reproduce: use the pytorch environment from Fiji, then run tnia-python's
  `2026_12_22_tight_junctions/20_cellpose_sam_scikit_ops.ipynb` (host on
  dev13).

---

## "Workers write ASCII" (878f8ec) not released

**Status:** open — waits for the next release.

- Until then notebooks set `PYTHONIOENCODING=ascii:backslashreplace`, for
  Windows consoles.

---

## microsam2: a `scale` parameter

**Status:** open

- micro-sam 2's cell models expect smaller cells. On the ~170 px tight
  junction cells, shrinking to half size first scored best
  (`~/code/i2k/tnia/review/tight_junctions_params/README.md`).
- The op can't do that, so napari users have to rescale the layer first.

---

## cellpose4: the `diameter` docstring is wrong for Cellpose 4

**Status:** open

- It says "0 lets Cellpose estimate". Cellpose 4 doesn't estimate: without a
  diameter it runs at the image's own scale.
- Worth adding to the `cellprob_threshold` docstring: a low value needs
  `flow_threshold` raised too, or the grown cells are thrown away (0.4 vs
  1.0: score 0.27 vs 0.71 on the CD31 image).

---

## A `fill_holes` op for labels

**Status:** open

- Offered on 2026-12-22 for microsam2 results with holes; not decided.
- Would go in `skop.ops.labels`, skimage environment, and show up in
  napari-skopkit.

---

## One release run for scikit-ops and its front ends

**Status:** open

- `bin/release.py` releases opspec, ophelper, oprunner and scikit-ops.
  napari-skopkit, napari-ai-lab and fiji-skopkit each have their own script.
- Idea: one script that runs each repo's own script in order and raises the
  minimums downstream; the Fiji part ends with steps for the user.
- `scripts/release.sh` (Nov 24) does the same job as `bin/release.py`;
  delete it?

---

## `website/opspec/op-contract.md`: draft, uncommitted

**Status:** open

- Draft from 2026-12-09, plus its line in `website/index.md`.

---

## Release the 3D segment ops

**Status:** decided: release once AI Lab's 3D testing settles. Committed
2026-12-30 (4c118b2).

- Committed: `cellpose4_3d`, `cellpose3_3d` (anisotropy,
  stitch_threshold, flow3D_smooth), `microsam_3d` (gap_closing,
  min_z_extent), `segment/stardist3d.py` (TF StarDist3D: demo + the Galindo
  models + model_dir).
- The 2D Cellpose ops now share model loading with these (`_net`).
- napari-ai-lab's 3d-instance profile needs this release.

---

## stardist2: waiting for weigertlab's release

**Status:** decided: integrate now, commit after their release.

- Uncommitted: `envs/stardist2/`, `segment/stardist2.py` (`stardist2`,
  `stardist2_3d`), `train/stardist2.py`.
- `envs/stardist2/pixi.toml` installs the private checkout by absolute path
  (the runner builds from a copy). Point it at PyPI or git after the release.
- Not exported from `skop.ops.segment` yet, on purpose.

---

## 3D training ops: TF StarDist 3D, StarDist2 anisotropy, Cellpose on planes

**Status:** open — from napari-ai-lab's 3d-instance work, 2026-12-24.

- No `train_stardist3d` for TF StarDist (Config3D, rays anisotropy from the
  labels).
- `train_stardist2` builds a 3D model from scratch without `anisotropy`.
- Cellpose trains on 2D planes; 3D patches would need cutting into planes.

---

## micro-sam 2 on volumes: tiling not checked

**Status:** open

- `microsam2` passes `tile_shape=(tile_size, tile_size)` when tiled; micro_sam
  v2 wants the full `(z, y, x)` for a 3D decoder volume. Only untiled volumes
  tested.
- Base SAM2 models (AMG) merge planes in Z; `gap_closing`/`min_z_extent` are
  not exposed for them.

---

## GPU memory across workers

**Status:** open.

Each environment is its own worker process with its own GPU pool (CuPy's,
PyTorch's cache), so workers compete for one GPU, and more collections mean
more workers. `Runner.release()` gives memory back by hand; nothing
coordinates them.

---

## Environments are isolated but not reproducible

**Status:** open — see [design 0020](design/0020-reproducible-environments.md).

`pixi.lock` is gitignored, so every user solves from scratch and two builds of
the same recipe a month apart differ. Committing the locks is most of the fix.

---

## The scikit-ops pin in each env goes stale silently

**Status:** open — bitten once, 2026-09-03.

`envs/*/pixi.toml` pins scikit-ops by git rev. Nothing bumps it, so a worker
runs whatever was current when someone last remembered. It was a month behind
and predated `src/skop/ops/train` entirely.

A checkout hides this: `host.py` prepends the checkout and shadows the pin. A
pip install appends instead, so the worker's own copy wins and the ops are
simply missing. Every developer sees it working and every user does not.

Fixed for now by bumping the rev. The real fix is pinning a released version,
which is [0020](design/0020-reproducible-environments.md)'s last point.

---

## Resolved

- **microsam2: `mode` (sparse/dense) and `beta`** (done 2026-12-30): committed
  as is in f364f3f; sparse stays the default.
- **Deconvolution peak memory follows `accelerate`** (done 2026-12-28): opspec `PeakMemory(only_if=, otherwise=)` in 74b1515, wired into the three Richardson-Lucy ops in e6a30de (numpy and cupy 15 / 18, clij2fft 12 / 15).
