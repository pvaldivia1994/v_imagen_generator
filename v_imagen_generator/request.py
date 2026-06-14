"""Request dataclasses for image generation.

GenerateRequest, LoraRequest, GenerationMode, and CancellationToken with field validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional, Union

from PIL import Image as PILImage


class GenerationMode(str, Enum):
    """Modo de generación. Auto-detectado si no se especifica."""

    TEXT_TO_IMAGE = "text_to_image"
    IMAGE_TO_IMAGE = "image_to_image"
    INPAINT = "inpaint"
    CONTROLNET = "controlnet"
    IP_ADAPTER = "ip_adapter"


@dataclass
class CancellationToken:
    """Shared token to cancel an in-progress generation.

    Pass the same instance to GenerateRequest, then set
    ``token.cancelled = True`` from another coroutine or callback
    to interrupt generation at the next step boundary.

    .. code-block:: python

        token = CancellationToken()
        request = GenerateRequest(prompt="...", cancellation_token=token)

        # From another coroutine:
        token.cancelled = True   # generation stops cooperatively
    """

    cancelled: bool = False


@dataclass
class LoraRequest:
    """A single LoRA adapter to apply during generation."""

    path: str
    """Filesystem path to the LoRA weights (``.safetensors``)."""

    weight: float = 1.0
    """Adapter weight / scale factor."""

    adapter_name: Optional[str] = None
    """Optional logical name. Auto-generated as ``lora_{index}`` if omitted."""


@dataclass
class GenerateRequest:
    """All parameters for a single image generation run.

    Validation is performed in ``__post_init__``:

    * ``prompt`` must be non-empty.
    * ``batch_size > 1`` with FLUX models raises ``ValueError``.
    * ``batch_size > 1`` with SDXL / XL models requires
      ``vram_profile="fast"``.
    """

    # --- Required ---
    prompt: str
    """The positive text prompt."""

    # --- Optional generation params ---
    negative_prompt: Optional[str] = None
    """Negative / undesired prompt."""

    model: Optional[str] = None
    """Logical model name — a key in ``settings.models``."""

    model_path: Optional[str] = None
    """Direct path to model weights. Takes precedence over ``model``."""

    model_type: str = "auto"
    """Model architecture: ``"auto"``, ``"sd15"``, ``"sdxl"``, ``"sd3"``, ``"flux"``."""

    mode: Optional[GenerationMode] = None
    """Auto-detectado: reference_image presente → IMAGE_TO_IMAGE, sino TEXT_TO_IMAGE."""

    reference_image: Optional[Union[str, Path, PILImage.Image]] = None
    """Ruta a archivo, Path, o PIL.Image ya cargada en memoria. None → txt2img."""

    strength: float = 0.75
    """0.0 = sin cambios, 1.0 = máximo cambio. Solo aplica si reference_image no es None."""

    resize_mode: str = "fit"
    """``"fit"``, ``"crop"``, ``"stretch"``, ``"none"``."""

    width: int = 512
    """Output image width in pixels."""

    height: int = 512
    """Output image height in pixels."""

    steps: int = 25
    """Number of inference steps."""

    cfg_scale: float = 7.0
    """Classifier-free guidance scale."""

    seed: Optional[int] = None
    """Random seed. ``None`` = random."""

    sampler: str = "euler"
    """Algoritmo de muestreo (euler, euler_a, heun, dpmpp_2m, dpmpp_sde, ddim, unipc)."""

    scheduler: str = "normal"
    """Sigma schedule (normal, karras, exponential, beta, sgm_uniform)."""

    batch_size: int = 1
    """Number of images to generate in one pipeline run."""

    loras: list[LoraRequest] = field(default_factory=list)
    """LoRA adapters to apply."""

    vae_path: Optional[str] = None
    """Optional path to a separate VAE file to use instead of the embedded one."""

    output_dir: Optional[str] = None
    """Override the settings-level output directory."""

    filename_prefix: str = "image"
    """Prefix for saved image files."""

    vram_profile: str = "balanced"
    """VRAM optimisation profile: ``"fast"``, ``"balanced"``, or ``"low"``."""

    save_metadata: bool = True
    """Whether to embed PNG metadata and write a JSON sidecar."""

    return_pil: bool = False
    """If ``True``, also return the PIL ``Image`` in ``ImageArtifact``.

    .. warning::
        Holding PIL images in memory increases VRAM pressure on low-memory
        GPUs (e.g. RTX 3050 8 GB). Use with care.
    """

    cancellation_token: Optional[CancellationToken] = None
    """Optional token for cooperative cancellation."""

    clip_skip: int = 0
    """Saltar N capas finales del text encoder CLIP (0 = desactivado)."""

    stop_at_clip_layer: int = 0
    """ComfyUI-style: 0=desactivado, -1=última capa, -2=saltea 1, ... -24=primera capa."""

    def __post_init__(self) -> None:
        """Validate fields after construction."""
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

            if "flux" in model_name:
                raise ValueError(
                    "batch_size > 1 is not supported with FLUX models. "
                    "FLUX requires batch_size=1."
                )

            if ("sdxl" in model_name or "xl" in model_name) and self.vram_profile != "fast":
                raise ValueError(
                    "batch_size > 1 with SDXL/XL models requires "
                    "vram_profile='fast'. Set vram_profile='fast' or "
                    "reduce batch_size to 1."
                )
