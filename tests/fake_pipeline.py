"""FakePipeline — simulates a Diffusers pipeline without a GPU.

Use in tests to verify event streaming, cancellation, and pipeline reuse
without loading real models.

Usage::

    from tests.fake_pipeline import FakePipeline, FakePipelineResult

    pipe = FakePipeline(model_type="sdxl")
    result = pipe(
        prompt="test",
        num_inference_steps=10,
        callback_on_step_end=my_callback,
    )
    assert len(result.images) == 10  # one per step
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from PIL import Image


# ---------------------------------------------------------------------------
# Fake pipeline result
# ---------------------------------------------------------------------------


@dataclass
class FakePipelineResult:
    """Result returned by ``FakePipeline.__call__``.

    Mirrors the attributes a real Diffusers pipeline returns.
    """

    images: List[Image.Image] = field(default_factory=list)
    """Generated PIL images (one per batch position)."""

    nsfw_content_detected: List[bool] = field(default_factory=list)
    """Placeholder for safety-checker output (always ``[False]``)."""


# ---------------------------------------------------------------------------
# FakePipeline
# ---------------------------------------------------------------------------


class FakePipeline:
    """Simulates a Diffusers pipeline for GPU-free testing.

    On ``__call__`` it iterates ``num_inference_steps`` times, invoking
    ``callback_on_step_end`` at each step, and returns a
    :class:`FakePipelineResult` with one dummy PIL image.

    Tracks method calls for test assertions (``unload_lora_weights``,
    ``load_lora_weights``, ``set_adapters``).
    """

    def __init__(self, model_type: str = "sd15", **kwargs) -> None:
        # Accept and ignore extra kwargs (torch_dtype, safety_checker, etc.)
        # that real pipeline classes receive during loading.
        self.model_type = model_type
        self.scheduler = None
        self.vae = None

        # Call tracking
        self.call_count: int = 0
        self.unload_lora_count: int = 0
        self.loaded_loras: List[Dict[str, Any]] = []
        self.set_adapter_calls: List[Dict[str, Any]] = []

        # Config simulation (needed by scheduler.from_config).
        # Use a dict so that real SchedulerClass.from_config() can
        # consume it without hitting the filesystem.
        self._scheduler_config = {
            "num_train_timesteps": 1000,
            "beta_start": 0.0001,
            "beta_end": 0.02,
            "beta_schedule": "linear",
            "trained_betas": None,
            "prediction_type": "epsilon",
        }

        self.scheduler = type(
            "FakeScheduler",
            (),
            {"config": dict(self._scheduler_config)},
        )()

    def __call__(
        self,
        prompt: str = "",
        num_inference_steps: int = 5,
        guidance_scale: float = 7.0,
        negative_prompt: Optional[str] = None,
        width: int = 512,
        height: int = 512,
        generator=None,
        callback_on_step_end: Optional[Callable] = None,
        **kwargs,
    ) -> FakePipelineResult:
        """Simulate a generation run.

        Iterates ``num_inference_steps``, calling ``callback_on_step_end``
        at each step, then returns a result with one dummy PIL image.
        """
        self.call_count += 1

        # Simulate step loop
        for step_index in range(num_inference_steps):
            if callback_on_step_end is not None:
                cb_kwargs = {"latents": None}
                try:
                    result = callback_on_step_end(
                        self, step_index, None, cb_kwargs
                    )
                    # If callback returns None (i.e. didn't modify kwargs), that's fine
                    if result is not None:
                        cb_kwargs = result
                except Exception:
                    # If the callback raised (e.g. GenerationCancelledError),
                    # stop the loop
                    break

        # Return a dummy result
        dummy_image = Image.new("RGB", (width, height), color=(64, 128, 255))
        return FakePipelineResult(images=[dummy_image])

    # ------------------------------------------------------------------
    # LoRA adapter simulation
    # ------------------------------------------------------------------

    def unload_lora_weights(self) -> None:
        """Simulate unloading LoRA adapters."""
        self.unload_lora_count += 1
        self.loaded_loras.clear()

    def load_lora_weights(
        self, path: str, adapter_name: Optional[str] = None
    ) -> None:
        """Simulate loading a LoRA adapter."""
        self.loaded_loras.append({"path": path, "adapter_name": adapter_name})

    def set_adapters(
        self,
        adapter_names: List[str],
        adapter_weights: Optional[List[float]] = None,
    ) -> None:
        """Simulate setting active adapters."""
        self.set_adapter_calls.append(
            {"names": list(adapter_names), "weights": list(adapter_weights or [])}
        )

    # ------------------------------------------------------------------
    # VRAM simulation stubs
    # ------------------------------------------------------------------

    def enable_attention_slicing(self) -> None:
        pass

    def enable_vae_slicing(self) -> None:
        pass

    def enable_model_cpu_offload(self) -> None:
        pass

    def to(self, device: str) -> None:
        pass
