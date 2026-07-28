"""Audio-specific utilities and optional dependency checks."""

from importlib.metadata import packages_distributions

if "torchaudio" not in packages_distributions():
    raise ImportError("Audio support requires `uv sync --extra audio`.")
