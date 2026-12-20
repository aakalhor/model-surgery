import os

# Deterministic cuBLAS (needed for bit-identical GPU training in the gradient baselines); must be set
# before the first CUDA call, so it lives in the package import.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
