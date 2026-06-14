"""VImagenGenerator — public API for image generation.

This is the main entry point for library consumers::

    from v_imagen_generator import VImagenGenerator, GenerateRequest

    gen = VImagenGenerator.from_json("config.json")
    result = await gen.generate_once(
        GenerateRequest(prompt="a cat")
    )
    print(result.images[0].path)

For progress streaming::

    async for event in gen.generate(request):
        if event.type == "progress":
            print(f"{event.percent:.0f}%")
"""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Callable, Dict, Optional

from v_imagen_generator.config import ConfigLoader, ImagenGeneratorSettings
from v_imagen_generator.generator import DiffusionGenerator, LifecycleEvent
from v_imagen_generator.model_manager import ModelManager
from v_imagen_generator.output import OutputManager
from v_imagen_generator.request import GenerateRequest
from v_imagen_generator.result import (
    CancelledEvent,
    CompletedEvent,
    ErrorEvent,
    GenerateResult,
    ProgressEvent,
)

logger = logging.getLogger(__name__)


class VImagenGenerator:
    """Main public API for image generation.

    Wires together *ConfigLoader*, *ModelManager*, *DiffusionGenerator*,
    and *OutputManager*.

    Args:
        settings: Loaded configuration.
    """

    def __init__(self, settings: ImagenGeneratorSettings) -> None:
        self.settings = settings
        self.model_manager = ModelManager(settings)
        self.output_manager = OutputManager(
            output_dir=settings.output_directory,
            auto_create=settings.auto_create_output_dir,
        )
        self.generator = DiffusionGenerator(
            settings=settings,
            model_manager=self.model_manager,
            output_manager=self.output_manager,
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_json(cls, path: str) -> "VImagenGenerator":
        """Create a generator from a JSON config file.

        Args:
            path: Filesystem path to the JSON config.

        Returns:
            A fully initialised :class:`VImagenGenerator`.
        """
        settings = ConfigLoader.load(path)
        return cls(settings)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    async def generate(
        self, request: GenerateRequest
    ) -> AsyncIterator[object]:
        """Async generator that streams lifecycle events.

        Yields:
            :class:`LifecycleEvent`, :class:`ProgressEvent`,
            :class:`CompletedEvent`, :class:`ErrorEvent`, or
            :class:`CancelledEvent`.

        Example::

            async for event in gen.generate(request):
                if event.type == "completed":
                    print("Done:", event.result.images[0].path)
        """
        async for event in self.generator.generate(request):
            yield event

    async def generate_once(
        self,
        request: GenerateRequest,
        on_progress: Optional[Callable[[ProgressEvent], None]] = None,
    ) -> GenerateResult:
        """Convenience wrapper that consumes the event stream.

        Args:
            request: The generation request.
            on_progress: Optional callback invoked on every progress event.

        Returns:
            The final :class:`GenerateResult`.

        Raises:
            RuntimeError: If generation did not produce a result.
        """
        final_result: Optional[GenerateResult] = None
        last_error: Optional[str] = None

        async for event in self.generator.generate(request):
            if isinstance(event, ProgressEvent) and on_progress is not None:
                on_progress(event)
            elif isinstance(event, CompletedEvent):
                final_result = event.result
            elif isinstance(event, ErrorEvent):
                last_error = event.message
            elif isinstance(event, CancelledEvent):
                last_error = event.message or "Generation was cancelled"

        if final_result is not None:
            return final_result

        raise RuntimeError(
            last_error or "Generation did not produce a result"
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def unload_model(self) -> None:
        """Unload the current pipeline and free GPU memory."""
        await self._run_in_executor(self.model_manager.unload_current)

    def get_model_info(self) -> Dict[str, Any]:
        """Return metadata about the currently loaded model.

        Returns:
            Dict with keys ``loaded``, ``model_path``, ``model_type``,
            ``scheduler``, ``loras``.
        """
        return self.model_manager.get_current_info()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    async def _run_in_executor(fn, *args, **kwargs):
        """Run a blocking function in the default thread executor."""
        import asyncio

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: fn(*args, **kwargs)
        )
