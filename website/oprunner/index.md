# oprunner

The scikit-ops oprunner is an implementation of the
[runner protocol](running-ops.md#runner-protocol) that uses
[Appose](https://github.com/apposed/appose) to create environments. It also
uses the peak memory information in op decorators to tile large images, and the
axes annotations to loop m-D ops over n-D data.

```{toctree}
:maxdepth: 2

running-ops
```
