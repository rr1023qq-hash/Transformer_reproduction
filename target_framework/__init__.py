"""Jittor implementation of the team's Transformer baseline."""

import os


def configure_jittor(device):
    """Select the requested device before Jittor compiles its first operators."""
    if device == "cpu":
        os.environ.setdefault("nvcc_path", "")

    import jittor as jt

    if device == "cuda" and not jt.has_cuda:
        raise RuntimeError("CUDA is unavailable in this Jittor installation.")
    jt.flags.use_cuda = int(device == "cuda")
    return jt
