from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from v_imagen_generator.request import GenerateRequest


@dataclass
class ImageArtifact:
    path: str
    seed: int
    width: int
    height: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerateResult:
    images: List[ImageArtifact]
    request: GenerateRequest
    model_info: Dict[str, Any]
    elapsed_seconds: float
