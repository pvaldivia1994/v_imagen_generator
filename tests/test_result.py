"""Tests for result and event dataclasses."""

from __future__ import annotations

from v_imagen_generator.request import GenerateRequest
from v_imagen_generator.result import (
    CancelledEvent,
    CompletedEvent,
    ErrorEvent,
    GenerateResult,
    ImageArtifact,
    ProgressEvent,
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


class TestProgressEvent:
    def test_defaults(self) -> None:
        ev = ProgressEvent()
        assert ev.type == "progress"
        assert ev.step == 0
        assert ev.total_steps == 0
        assert ev.percent == 0.0
        assert ev.message == ""

    def test_progress_values(self) -> None:
        ev = ProgressEvent(step=5, total_steps=20, percent=25.0, message="Generating")
        assert ev.percent == 25.0
        assert ev.message == "Generating"

    def test_monotonic_type(self) -> None:
        ev = ProgressEvent()
        assert ev.type == "progress"
        # The type literal is a string we can compare
        assert ev.type == "progress"


class TestCompletedEvent:
    def test_defaults(self) -> None:
        ev = CompletedEvent()
        assert ev.type == "completed"
        assert ev.result is None

    def test_with_result(self) -> None:
        req = GenerateRequest(prompt="test")
        result = GenerateResult(
            images=[],
            request=req,
            model_info={},
            elapsed_seconds=1.0,
        )
        ev = CompletedEvent(result=result)
        assert ev.result is not None
        assert ev.result.elapsed_seconds == 1.0


class TestErrorEvent:
    def test_defaults(self) -> None:
        ev = ErrorEvent()
        assert ev.type == "error"
        assert ev.message == ""
        assert ev.exception is None

    def test_with_values(self) -> None:
        exc = ValueError("bad things")
        ev = ErrorEvent(message="Something went wrong", exception=exc)
        assert ev.message == "Something went wrong"
        assert isinstance(ev.exception, ValueError)
        assert str(ev.exception) == "bad things"


class TestCancelledEvent:
    def test_defaults(self) -> None:
        ev = CancelledEvent()
        assert ev.type == "cancelled"
        assert ev.message == ""

    def test_with_message(self) -> None:
        ev = CancelledEvent(message="User interrupted")
        assert ev.message == "User interrupted"
