"""V6.1 stele geometry. Never initialise an accelerator in a producer."""

import os

for lib in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "VECLIB_MAXIMUM", "BLIS"):
    os.environ[lib + "_NUM_THREADS"] = "1"
os.environ.update(OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
