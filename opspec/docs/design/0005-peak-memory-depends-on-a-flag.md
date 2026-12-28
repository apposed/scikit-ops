# 0005 — Peak memory that depends on a flag

## Background

A tiler sizes tiles from an op's `PeakMemory`: so many copies of the padded
input at once. Some ops need more copies when an option is on. Richardson-Lucy
with `accelerate=True` keeps three more arrays (the previous estimate and the
last two steps): 18 copies instead of 15. With one fixed number, a plain run
is planned as if it were accelerated, and its tiles come out smaller than they
need to be.

`Overlap` already has this: `only_if="noncirc", otherwise=10`.

## Decision

`PeakMemory` gets the same two fields:

```python
PeakMemory(18, "float32", device="gpu", only_if="accelerate", otherwise=15)
```

`scale` applies when the named parameter is true, `otherwise` when it is
false. `resolve(values)` picks one for a call, and a runner's tiler calls it
with the op's defaults and the call's arguments, as it does for overlap and
pad. Both fields or neither; `@op` rejects a name that is not a parameter.

## Consequences

- A plain run is planned for the memory it uses.
- One switch only. Memory that depends on more than one flag, or on a
  number, needs the op's `sizing` function instead.
- An op without the fields has the same JSON as before; one with them adds
  `only_if` and `otherwise`. An older opspec cannot read that op's JSON (it
  passes every key to `PeakMemory`), so the ops that use the fields need
  this opspec as their minimum. A front end that skips unknown keys counts
  `scale`, here the larger case, which is safe.
