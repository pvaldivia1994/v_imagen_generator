"""Result and event dataclasses for image generation.

Consumers inspect the ``type`` field on events to discriminate:

.. code-block:: python

    async for event in generator.generate(request):
        if event.type == "progress":
            print(f"{event.percent:.0f}%")
        elif event.type == "completed":
            print("Done:", event.result.images[0].path)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from v_imagen_generator.request import GenerateRequest


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class ImageArtifact:
    """Metadata about a single generated image saved to disk."""

    path: str
    """Absolute filesystem path to the saved PNG."""

    seed: int
    """Seed used for this image."""

    width: int
    """Image width in pixels."""

    height: int
    """Image height in pixels."""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Full generation metadata dict (matches JSON sidecar content)."""


@dataclass
class GenerateResult:
    """Final result of a successful generation."""

    images: List[ImageArtifact]
    """One entry per generated image (length matches ``batch_size``)."""

    request: GenerateRequest
    """The request that produced this result."""

    model_info: Dict[str, Any]
    """Information about the model used (type, path, etc.)."""

    elapsed_seconds: float
    """Total wall-clock time for the generation in seconds."""


# ---------------------------------------------------------------------------
# Event types
# ---------------------------------------------------------------------------


@dataclass
class ProgressEvent:
    """Emitted periodically during the inference step loop."""

    type: Literal["progress"] = "progress"
    step: int = 0
    """Current step index (0-based)."""

    total_steps: int = 0
    """Total number of inference steps."""

    percent: float = 0.0
    """Completion percentage in ``[0.0, 100.0]``."""

    message: str = ""
    """Human-readable status message."""


@dataclass
class CompletedEvent:
    """Emitted when generation finishes successfully."""

    type: Literal["completed"] = "completed"
    result: Optional[GenerateResult] = None
    """The final generation result."""


@dataclass
class ErrorEvent:
    """Emitted when generation fails with an exception."""

    type: Literal["error"] = "error"
    message: str = ""
    """Human-readable error description."""

    exception: Optional[Exception] = None
    """The original exception, if available."""


@dataclass
class CancelledEvent:
    """Emitted when generation is cancelled via ``CancellationToken``."""

    type: Literal["cancelled"] = "cancelled"
    message: str = ""
    """Reason or context for the cancellation."""
