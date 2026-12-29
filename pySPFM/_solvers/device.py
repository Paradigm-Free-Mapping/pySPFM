"""Choice of the device (CPU or GPU) on which JAX runs the solvers."""

from functools import wraps

import jax

DEVICES = ("auto", "cpu", "gpu")


def resolve_device(device="auto"):
    """Return the JAX device that corresponds to a device name.

    Parameters
    ----------
    device : {"auto", "cpu", "gpu"}, optional
        "auto" uses JAX's default device, which is a GPU if JAX was installed with GPU
        support and finds one, and the CPU otherwise. By default "auto".

    Returns
    -------
    jax.Device
        Device to run the solvers on.
    """
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device!r}.")
    if device == "auto":
        default = jax.config.jax_default_device or jax.devices()[0]
        return jax.devices(default)[0] if isinstance(default, str) else default
    try:
        return jax.devices(device)[0]
    except RuntimeError as error:
        if device == "cpu":
            raise
        raise RuntimeError(
            "device='gpu' was requested, but JAX cannot find a GPU. On Linux with an NVIDIA GPU, "
            "install GPU support with: pip install 'pySPFM[cuda12]'."
        ) from error


def is_gpu(device):
    """Tell whether a JAX device is a GPU."""
    return device.platform != "cpu"


def on_cpu(func):
    """Make a function run its JAX operations on the CPU, also in worker threads.

    Voxel-by-voxel solvers launch many tiny operations, which are slower on a GPU.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        with jax.default_device(jax.devices("cpu")[0]):
            return func(*args, **kwargs)

    return wrapper


def batch_size(device, bytes_per_voxel, n_voxels, max_bytes=4 * 1024**3):
    """Return how many voxels to solve at once within a memory budget.

    Parameters
    ----------
    device : jax.Device
        Device the solver runs on.
    bytes_per_voxel : int
        Approximate working memory needed for one voxel.
    n_voxels : int
        Number of voxels to solve.
    max_bytes : int, optional
        Upper limit of the budget, by default 4 GiB.

    Returns
    -------
    int
        Number of voxels per batch.
    """
    stats = device.memory_stats() or {}
    if "bytes_limit" in stats:
        free = stats["bytes_limit"] - stats.get("bytes_in_use", 0)
        max_bytes = min(max_bytes, free // 2)
    return int(max(1, min(n_voxels, max_bytes // bytes_per_voxel)))
