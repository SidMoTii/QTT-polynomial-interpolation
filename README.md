# QTT-polynomial-interpolation
This repo contains a handful of useful techniques for TT interpolation in 1D, 2D and 3D

## Paper benchmark data

The [paper benchmarks archive](metrics/data/paper-benchmarks.tar.gz) contains the saved
pivots, tensor cores, and run data for the manuscript figures. From the repository
root of a fresh checkout, extract it before rerunning the benchmark plotters.

```sh
tar -xzf metrics/data/paper-benchmarks.tar.gz
```

The archive restores the paths used by the plotting scripts. Git ignores the
extracted run files. Earlier benchmark manifests may require the separate
historical experiment archive.
