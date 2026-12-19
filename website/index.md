# scikit-ops

scikit-ops is both a collection of sub-projects with the machinery to write
and run ops, and a collection of ops.

An op is just a function. It can be run as just a function.

However, ops have decorators and parameter annotations that hold information,
so they can also be run in more complicated ways:

1. Ops can be run in worker environments.
2. Op annotations can contain the axes the op works on, so the parent program
   can loop over the rest and slice.
3. The op decorator can contain how much memory the op uses, so the parent
   program can tile big data.
4. Op parameter annotations can contain the object types (`np.ndarray`,
   `Array`, `MultiscaleArray`) and data types (float, int, complex).

## [opspec](opspec/index.md)

opspec contains the definitions of the `@op` decorator and the parameter
annotations. scikit-ops' oprunner is an implementation that can parse the
decorator and annotations and run the ops. Other implementations that read
opspec can share the same ops. Other op collections that follow opspec can be
run with scikit-ops' oprunner.

- [Writing ops](opspec/writing-ops.md)

## [oprunner](oprunner/index.md)

The scikit-ops oprunner is an implementation of the
[runner protocol](oprunner/running-ops.md#runner-protocol) that uses
[Appose](https://github.com/apposed/appose) to create environments. It also
uses the peak memory information in op decorators to tile large images, and the
axes annotations to loop m-D ops over n-D data.

- [Running ops](oprunner/running-ops.md)

```{toctree}
:hidden:

opspec/index
oprunner/index
```
