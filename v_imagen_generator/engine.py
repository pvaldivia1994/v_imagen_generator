from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

from v_imagen_generator.config import ConfigLoader, ImagenGeneratorSettings
from v_imagen_generator.generator import DiffusionGenerator
from v_imagen_generator.model_manager import ModelManager
from v_imagen_generator.output import OutputManager
from v_imagen_generator.request import GenerateRequest
from v_imagen_generator.result import GenerateResult

logger = logging.getLogger(__name__)


class VImagenGenerator:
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

    @classmethod
    def from_json(cls, path: str) -> "VImagenGenerator":
        settings = ConfigLoader.load(path)
        return cls(settings)

    def generate(
        self,
        request: GenerateRequest,
        on_progress: Optional[Callable[[int, int, float, str], None]] = None,
    ) -> GenerateResult:
        return self.generator.generate(request, on_progress=on_progress)

    def unload_model(self) -> None:
        self.model_manager.unload_current()

    def get_model_info(self) -> Dict[str, Any]:
        return self.model_manager.get_current_info()
