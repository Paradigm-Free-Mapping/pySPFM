# Installation

`pySPFM` needs Python 3.10 or later. Install it with `pip`, which also installs the packages it
depends on:

```bash
pip install pySPFM
```

(gpu-support)=

## GPU support

On Linux with an NVIDIA GPU, install `pySPFM` with:

```bash
pip install "pySPFM[cuda12]"
```

This adds the CUDA 12 version of JAX, which needs an NVIDIA driver but no separate CUDA
installation. See {ref}`running-on-a-gpu` for how to use it.

## Check the installation

You can confirm that `pySPFM` has successfully installed by launching a Python instance and running:

```python
import pySPFM
```

You can check that it is available through the command line interface (CLI) with:

```bash
pySPFM --help
```

If no error occurs, `pySPFM` has correctly installed in your environment!
