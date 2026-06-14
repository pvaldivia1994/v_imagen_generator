# v_imagen_generator — Reusable Python library for local image generation with Diffusers
#
# Public API exports. VImagenGenerator (engine) will be added in PR 2.
# This __init__.py stays stable as the package is refactored into modules later.

from v_imagen_generator.engine import VImagenGenerator
from v_imagen_generator.generator import LifecycleEvent
from v_imagen_generator.request import CancellationToken, GenerateRequest, LoraRequest
from v_imagen_generator.result import (
    CancelledEvent,
    CompletedEvent,
    ErrorEvent,
    GenerateResult,
    ImageArtifact,
    ProgressEvent,
)
from v_imagen_generator.config import ConfigLoader, ImagenGeneratorSettings
from v_imagen_generator.output import OutputManager

__all__ = [
    # Main API
    "VImagenGenerator",
    # Request types
    "CancellationToken",
    "GenerateRequest",
    "LoraRequest",
    # Result types
    "GenerateResult",
    "ImageArtifact",
    # Event types
    "LifecycleEvent",
    "ProgressEvent",
    "CompletedEvent",
    "ErrorEvent",
    "CancelledEvent",
    # Config
    "ImagenGeneratorSettings",
    "ConfigLoader",
    # Output
    "OutputManager",
]
