from __future__ import annotations

from v_imagen_generator.request import GenerateRequest
from v_imagen_generator.result import (
    GenerateResult,
    ImageArtifact,
)


class TestImageArtifact:
    def test_minimal(self) -> None:
        art = ImageArtifact(path="/out/img.png", seed=42, width=512, height=512)
        assert art.path == "/out/img.png"
        assert art.seed == 42
        assert art.width == 512
        assert art.height == 512
        assert art.metadata == {}

    def test_with_metadata(self) -> None:
        meta = {"prompt": "test", "steps": 25}
        art = ImageArtifact(
            path="/out/img.png", seed=1, width=1024, height=1024, metadata=meta
        )
        assert art.metadata["prompt"] == "test"
        assert art.metadata["steps"] == 25


class TestGenerateResult:
    def test_construction(self) -> None:
        req = GenerateRequest(prompt="test")
        images = [
            ImageArtifact(path="/out/img_0001.png", seed=42, width=512, height=512),
        ]
        result = GenerateResult(
            images=images,
            request=req,
            model_info={"type": "sdxl", "path": "/models/model.safetensors"},
            elapsed_seconds=12.5,
        )
        assert len(result.images) == 1
        assert result.request is req
        assert result.model_info["type"] == "sdxl"
        assert result.elapsed_seconds == 12.5
