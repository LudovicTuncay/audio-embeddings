"""Import CPU loader dependencies in the forkserver, never in the trainer.

Register this module by name with multiprocessing.set_forkserver_preload().
Native libraries must stay single-threaded in the process that forks workers.
"""

import importlib
import os

# Set these before importing numerical libraries. Changing them in the trainer
# would also change its compute settings; this module runs in the clean server.
# DataLoader already sets each worker's PyTorch intra-op threads to one.
for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_variable] = "1"

# Keep this list deliberately small. pandas imports PyArrow, which starts a
# jemalloc background thread in the current environment; Lightning and the data
# package also import pandas transitively. Those imports must stay in workers.
# The large PyTorch libraries and CPU audio/HDF5 dependencies are safe to share.
try:
    for _module in ("torch", "torchaudio", "numpy", "h5py"):
        importlib.import_module(_module)
except ImportError as exc:
    # Python 3.12 silently ignores ImportError from preload modules.
    raise RuntimeError("Unable to preload AudioSet worker dependencies") from exc

if importlib.import_module("torch").cuda.is_initialized():
    raise RuntimeError("AudioSet forkserver preloading must not initialize CUDA")
