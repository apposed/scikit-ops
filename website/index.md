# scikit-ops

scikit-ops is both a collection of sub-projects with the machinery to write
and run ops, and a collection of ops.

An op is just a function. It can be run as just a function.

However, ops have decorators and parameter annotations that hold information,
so they can also be run in more complicated ways:

1. Ops can be run in worker environments.
2. Ops can say which axes they work on, so the parent program can loop over
   the rest and slice.
3. Ops can say how much memory they use, so the parent program can tile big
   data.
4. Op parameters can say which object types they take (`np.ndarray`, `Array`,
   `MultiscaleArray`) and which data types (float, int, complex).

## opspec

opspec describes ops: what an op takes, what it returns, and how it can be
run. scikit-ops' oprunner is one implementation that runs them. Another
implementation that reads the same description can share ops with it.

```{toctree}
:maxdepth: 2

opspec/writing-ops
```

## oprunner

```{toctree}
:maxdepth: 2

oprunner/running-ops
```
