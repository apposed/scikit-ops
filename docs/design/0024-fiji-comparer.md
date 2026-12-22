# 0024 — Comparing segmenters in Fiji

**Status:** proposed. Nothing built, and not part of the current iteration,
which stops at a script that builds the comparison hyperstack (see *First
iteration* below). The window is fiji-skopkit's; it is written here because
this is where the design docs live.

## The problem

Choosing a segmenter means running several — Cellpose 3 and 4, micro-sam 1
and 2, StarDist, often the same op at two settings — on the same images and
looking at the results together. In Fiji today that is one menu command per
run, one result window per run, and the comparing is done by eye across
windows. Every op is already a command with a settings dialog. What is
missing is a place that holds several configured commands at once, runs them
over the same input, and puts the results in one view.

## The window

**Plugins > scikit-ops > Compare...**

```
┌ Compare segmenters ─────────────────────────────────┐
│ Input  (•) Active image   ( ) Folder [.....] [...]  │
│ Output folder [.....] [...]        (folder input)   │
├─────────────────────────────────────────────────────┤
│ [cellpose4] [cellpose4 #2] [microsam2]              │
│                                                     │
│    ...the op's own settings panel...                │
│                                                     │
├─────────────────────────────────────────────────────┤
│ [Add ▾] [Remove]                      [Run] [Cancel]│
├─────────────────────────────────────────────────────┤
│ log                                                 │
└─────────────────────────────────────────────────────┘
```

The layout is clij2-fft's `RichardsonLucyGUI`: settings above, the log full
width below, in a vertical split that gives the log whatever height is
spare. The log is clij2-fft's `LogPane` — a `JTextPane` with `section`,
`info` and `warn`, mirrored to the `LogService` — and can be copied nearly
as is.

## A tab is a module

Each tab holds a `Module` made from the op's `ModuleInfo`. Its settings
panel is built by SciJava's Swing input harvester — `createInputPanel()`,
then `buildPanel(panel, module)` — and embedded in the tab; on Run,
`processResults(panel, module)` reads the widgets back into the module. So
a tab looks exactly like the command's dialog: same labels, sliders,
choices, defaults and callbacks, with no UI code per op. The image input is
resolved before the panel is built, so the tab shows no image chooser; the
comparer supplies the image.

The tabs use `OpModuleInfo`, the generic path every op already goes
through, not the generated `ScikitOpsCommands`. Every op is available without
regenerating anything, and the generic path already knows a parameter may be
None (`Params.input` marks a nullable one not required), which is what
micro-sam 2's "None means the model's tuned value" needs. Whether the Swing
widgets can show and hand back an empty value is to be checked, not assumed.

**Add ▾** lists the ops that return a label image. The same op can be added
twice; the tabs are independent modules, titled by op name, with `#2`,
`#3` for repeats.

## Running

Run works off the event thread. For each input, for each tab: a fresh module
from the tab's values, the image set, run through skop without Fiji's
display post-processing, label output collected. A 2D op on a stack is
adapted plane by plane by skop itself ([0005](0005-dimensional-adaptation.md)),
so a time sequence is one call per method, not one per frame.

One method failing is logged and the rest go on. Cancel stops between
methods, and inside one where the op checks `cancel_requested()`.

```
== mitosis.tif  51 frames ==
cellpose4        41 objects/frame   12.3 s
cellpose4 #2     38 objects/frame   12.1 s
microsam2        building environment pytorch...
```

Environment builds and first-run model downloads land in the same log, so a
slow first run reads as progress, not a hang.

## Output

**Active image.** A comparison hyperstack: channel 1 the raw image in grey,
then one channel per tab with that method's label outlines in its own
colour, named after the tab, in composite mode. The z and t sliders are the
input's; the Channels Tool checkboxes turn methods on and off. Alongside it,
a table of object counts by method and frame, and a plot of count per frame
with one line per method — where the lines part is where to look.

**Folder.** No windows. Each method's label images in its own subfolder,
`<output>/<tab title>/<file>.tif`, a `counts.csv` of file by method, and a
`settings.json` of what ran.

## First iteration

A script, not the window: a fixed list of methods at their defaults, the
active image in, the comparison hyperstack and the counts out. It settles
the output, the view, and how several environments behave on one GPU, before
any Swing is written. The code that builds the hyperstack should live in
fiji-skopkit from the start, callable from the script, so the window reuses
it rather than re-deriving it.

## GPU memory

Each environment is its own worker process, and a worker keeps its model
resident ([0019](0019-model-residency.md)). Tabs from different environments —
Cellpose 3 in its own, Cellpose 4 and micro-sam 2 in pytorch — leave several
workers holding models at once, which may not fit a laptop GPU. Running tabs
grouped by environment, and releasing each worker before the next group,
needs 0019's `runner.release(env)`. Until that exists: group by environment
and say so in the log.

## Driving from code

As clij2-fft's GUI does: add a tab, set a value, press Run, read the log's
lines — so the window can be tested without clicking.

## Not decided

- Whether tab titles are editable.
- Saving and loading a set of tabs (op plus settings, as JSON). Cheap;
  second version.
- Outlines, or filled labels at partial opacity. Outlines first.
- What else Add lists. Detectors return boxes, denoisers images; both would
  need their own kind of comparison view.
- Whether a folder run also writes a comparison hyperstack per file.
