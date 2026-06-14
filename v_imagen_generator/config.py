"""Configuration loading and settings dataclass for v_imagen_generator.

Supports loading from JSON files and merging CLI-style overrides.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


# ---------------------------------------------------------------------------
# torch.dtype mapping (string → actual torch dtype)
# ---------------------------------------------------------------------------

TORCH_DTYPE_MAP: Dict[str, str] = {
    "fp16": "torch.float16",
    "bf16": "torch.bfloat16",
    "fp32": "torch.float32",
}
"""Maps config ``torch_dtype`` strings to their ``torch.dtype`` equivalents."""


# ---------------------------------------------------------------------------
# Defaults per model type
# ---------------------------------------------------------------------------

MODEL_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "sdxl": {
        "width": 1024,
        "height": 1024,
        "steps": 25,
        "cfg_scale": 7.0,
    },
    "flux": {
        "width": 1024,
        "height": 1024,
        "steps": 4,
        "cfg_scale": 0.0,
    },
    "sd15": {
        "width": 512,
        "height": 512,
        "steps": 25,
        "cfg_scale": 7.5,
    },
}
"""Fallback generation parameters keyed by model type."""


# ---------------------------------------------------------------------------
# Settings dataclass
# ---------------------------------------------------------------------------


@dataclass
class ImagenGeneratorSettings:
    """Global configuration for the generator.

    Mirrors the JSON config schema.  Nested ``models`` and ``model_defaults``
    are stored as plain dicts for flexibility.
    """

    # --- Paths ---
    models_directory: str = ""
    """Base directory for model files."""

    output_directory: str = ""
    """Directory where generated images are saved."""

    default_model: str = ""
    """Logical model name used when request does not specify one."""

    # --- Runtime ---
    default_scheduler: str = "euler"
    """Scheduler used when request does not specify one."""

    device: str = "cuda"
    """Torch device (``"cuda"``, ``"cpu"``, ``"mps"``)."""

    torch_dtype: str = "fp16"
    """Precision: ``"fp16"``, ``"bf16"``, or ``"fp32"``."""

    vram_profile: str = "balanced"
    """Default VRAM profile: ``"fast"``, ``"balanced"``, or ``"low"``."""

    max_loras: int = 2
    """Maximum number of LoRA adapters allowed per request."""

    save_metadata: bool = True
    """Default value for ``GenerateRequest.save_metadata``."""

    auto_create_output_dir: bool = True
    """Automatically create ``output_directory`` if it does not exist."""

    # --- Model registry ---
    models: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    """Registered models keyed by logical name.

    Each entry has ``path`` (str) and ``type`` (str, e.g. ``"sdxl"``).
    Loaded from the ``models`` JSON block.
    """

    model_defaults: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        k: dict(v) for k, v in MODEL_DEFAULTS.items()
    })
    """Per-type default overrides. Initialised from ``MODEL_DEFAULTS``."""


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------


class ConfigLoader:
    """Loads and merges configuration from JSON files and CLI overrides."""

    @staticmethod
    def load(path: str) -> ImagenGeneratorSettings:
        """Load settings from a single JSON file.

        Args:
            path: Filesystem path to the JSON config file.

        Returns:
            Populated :class:`ImagenGeneratorSettings`.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ConfigLoader._from_dict(data)

    @staticmethod
    def merge_json_cli(
        json_path: str, cli_overrides: Dict[str, Any]
    ) -> ImagenGeneratorSettings:
        """Load JSON config and overlay CLI-style overrides.

        CLI values take precedence over JSON values.

        Args:
            json_path: Path to the base JSON config file.
            cli_overrides: Flat dict of overrides (e.g. ``{"device": "cpu"}``).

        Returns:
            Merged :class:`ImagenGeneratorSettings`.
        """
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Shallow merge — top-level keys from cli_overrides win.
        data.update(cli_overrides)
        return ConfigLoader._from_dict(data)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _from_dict(data: Dict[str, Any]) -> ImagenGeneratorSettings:
        """Build :class:`ImagenGeneratorSettings` from a raw dict.

        Extracts nested ``models`` and ``model_defaults`` before passing
        remaining keys to the dataclass constructor.
        """
        known_nested = {"models", "model_defaults"}
        flat = {k: v for k, v in data.items() if k not in known_nested}
        settings = ImagenGeneratorSettings(**flat)

        if "models" in data and isinstance(data["models"], dict):
            settings.models = data["models"]

        if "model_defaults" in data and isinstance(data["model_defaults"], dict):
            settings.model_defaults = data["model_defaults"]

        return settings

    @staticmethod
    def resolve_torch_dtype(dtype_str: str) -> str:
        """Resolve a config dtype string to its ``torch.dtype`` name.

        Args:
            dtype_str: One of ``"fp16"``, ``"bf16"``, ``"fp32"``.

        Returns:
            The corresponding torch dtype string (e.g. ``"torch.float16"``).

        Raises:
            ValueError: If ``dtype_str`` is not recognised.
        """
        dtype = TORCH_DTYPE_MAP.get(dtype_str)
        if dtype is None:
            raise ValueError(
                f"Unknown torch_dtype: {dtype_str!r}. "
                f"Expected one of: {', '.join(TORCH_DTYPE_MAP)}"
            )
        return dtype

    @staticmethod
    def resolve_model_path(
        settings: ImagenGeneratorSettings,
        model_name: Optional[str] = None,
        model_path: Optional[str] = None,
    ) -> Optional[str]:
        """Resolve the effective model path by precedence.

        Precedence:
        1. ``model_path`` (direct path)
        2. ``model_name`` → ``settings.models[name].path``
        3. ``settings.default_model`` → ``settings.models[default].path``

        Args:
            settings: Current settings instance.
            model_name: Logical model name from the request.
            model_path: Direct model path from the request.

        Returns:
            Resolved filesystem path, or ``None`` if nothing matches.
        """
        # 1. Direct path wins
        if model_path:
            return model_path

        # 2. Look up model name in registry
        if model_name and model_name in settings.models:
            entry = settings.models[model_name]
            if isinstance(entry, dict):
                return entry.get("path")
            return entry  # bare string

        # 3. Fallback to default_model
        if settings.default_model:
            return ConfigLoader.resolve_model_path(
                settings, model_name=settings.default_model
            )

        return None
