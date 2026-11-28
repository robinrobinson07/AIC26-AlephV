"""Multimodal video processing and retrieval pipeline."""

import os


def pipeline_env(name: str, default: str) -> str:
    """Read a pipeline setting, including environment variables from archived runs."""
    return os.environ.get(f"AIC_{name}", os.environ.get(f"AIC_V10_{name}", default))
