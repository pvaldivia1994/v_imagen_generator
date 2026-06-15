from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Union

from PIL import Image as PILImage


class GenerationMode(str, Enum):
    TEXT_TO_IMAGE = "text_to_image"
    IMAGE_TO_IMAGE = "image_to_image"
    INPAINT = "inpaint"
    CONTROLNET = "controlnet"
    IP_ADAPTER = "ip_adapter"


@dataclass
class LoraRequest:
    path: str
    weight: float = 1.0
    adapter_name: Optional[str] = None


@dataclass
class GenerateRequest:
    prompt: str

    negative_prompt: Optional[str] = None
    model: Optional[str] = None
    model_path: Optional[str] = None
    model_type: str = "auto"
    model_family: Optional[str] = None
    workflow_profile: Optional[str] = None
    mode: Optional[GenerationMode] = None
    reference_image: Optional[Union[str, Path, PILImage.Image]] = None
    strength: float = 0.75
    resize_mode: str = "fit"
    width: int = 512
    height: int = 512
    steps: int = 25
    cfg_scale: float = 7.0
    seed: Optional[int] = None
    sampler: str = "euler"
    scheduler: str = "euler"
    batch_size: int = 1
    loras: list[LoraRequest] = field(default_factory=list)
    vae_path: Optional[str] = None
    output_dir: Optional[str] = None
    filename_prefix: str = "image"
    vram_profile: str = "balanced"
    save_metadata: bool = True
    return_pil: bool = False
    clip_skip: int = 0
    stop_at_clip_layer: int = 0

    tiny_vae: bool = False
    manual_overrides: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.prompt or not self.prompt.strip():
            raise ValueError("prompt must not be empty")

        if self.strength < 0.0 or self.strength > 1.0:
            raise ValueError("strength must be between 0.0 and 1.0")

        if self.resize_mode not in ("fit", "crop", "stretch", "none"):
            raise ValueError(
                f"resize_mode must be one of fit, crop, stretch, none, got {self.resize_mode!r}"
            )

        if self.stop_at_clip_layer != 0 and (self.stop_at_clip_layer < -24 or self.stop_at_clip_layer > -1):
            raise ValueError(
                f"stop_at_clip_layer must be 0 (disabled), or between -24 and -1, "
                f"got {self.stop_at_clip_layer}"
            )

        if self.batch_size > 1:
            model_name = (self.model or "").lower()
            family_name = (self.model_family or "").lower()

            if "flux" in model_name or "flux" in family_name:
                raise ValueError(
                    "batch_size > 1 is not supported with FLUX models. "
                    "FLUX requires batch_size=1."
                )

            if (
                "sdxl" in model_name
                or "xl" in model_name
                or "sdxl" in family_name
                or "pony" in family_name
                or "illustrious" in family_name
            ) and self.vram_profile != "fast":
                raise ValueError(
                    "batch_size > 1 with SDXL/XL models requires "
                    "vram_profile='fast'. Set vram_profile='fast' or "
                    "reduce batch_size to 1."
                )
