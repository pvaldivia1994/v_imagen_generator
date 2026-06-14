"""Integration tests for the full generation pipeline with FakePipeline.

Tests cover:
- Event stream lifecycle (queued → progress → completed)
- Pipeline reuse between consecutive generations
- Cancellation mid-generation
- Error propagation

All tests run without GPU by patching model loading to use FakePipeline.
"""

from __future__ import annotations

import asyncio
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.fake_pipeline import FakePipeline
from v_imagen_generator.generator import DiffusionGenerator
from v_imagen_generator.model_manager import PIPELINE_MAP, ModelManager
from v_imagen_generator.output import OutputManager
from v_imagen_generator.request import CancellationToken, GenerateRequest
from v_imagen_generator.result import (
    CancelledEvent,
    CompletedEvent,
    GenerateResult,
    ProgressEvent,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run(coro):
    """Run an async function synchronously."""
    return asyncio.run(coro)


def _make_settings(**overrides) -> SimpleNamespace:
    """Create minimal settings for testing."""
    defaults = dict(
        models_directory="",
        output_directory=tempfile.mkdtemp(prefix="vimg_int_"),
        default_model="",
        torch_dtype="fp16",
        max_loras=2,
        auto_create_output_dir=True,
        models={},
        model_defaults={},
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _inject_fake_pipeline():
    """Patch model loading so ModelManager uses FakePipeline.

    Call this before creating a ModelManager or DiffusionGenerator.
    Returns a cleanup function.
    """
    # Add factory classmethods to FakePipeline
    def _from_single_file(cls, *args, **kwargs):
        return cls(*args, **kwargs)

    def _from_pretrained(cls, *args, **kwargs):
        return cls(*args, **kwargs)

    FakePipeline.from_single_file = classmethod(_from_single_file)
    FakePipeline.from_pretrained = classmethod(_from_pretrained)

    patches = [
        patch("torch.cuda.is_available", return_value=False),
        patch("os.path.isfile", return_value=True),
        patch.dict(PIPELINE_MAP, {"sd15": FakePipeline, "sdxl": FakePipeline}),
    ]
    for p in patches:
        p.start()
    return lambda: [p.stop() for p in patches]


def _make_generator(settings=None) -> DiffusionGenerator:
    """Create a DiffusionGenerator wired to use FakePipeline."""
    if settings is None:
        settings = _make_settings()
    mm = ModelManager(settings)
    om = OutputManager(
        output_dir=settings.output_directory,
        auto_create=getattr(settings, "auto_create_output_dir", True),
    )
    return DiffusionGenerator(settings=settings, model_manager=mm, output_manager=om)


# ---------------------------------------------------------------------------
# Helpers: request factory
# ---------------------------------------------------------------------------


def _req(**kwargs) -> GenerateRequest:
    """Create a GenerateRequest with a dummy model_path for testing."""
    overrides = dict(model_path="/test/model.safetensors")
    overrides.update(kwargs)
    return GenerateRequest(**overrides)


# ---------------------------------------------------------------------------
# Event stream lifecycle
# ---------------------------------------------------------------------------


class TestEventStreamLifecycle:
    """Verify the correct sequence of events during a generation."""

    def setup_method(self) -> None:
        """Reset singleton and inject FakePipeline before each test."""
        ModelManager._instance = None
        ModelManager._initialized = False
        self._cleanup = _inject_fake_pipeline()

    def teardown_method(self) -> None:
        self._cleanup()

    # --- collect events helper ---------------------------------------

    def _collect(self, gen, req) -> list:
        """Consume an async generator and return all events as a list."""

        async def _inner():
            events = []
            async for ev in gen.generate(req):
                events.append(ev)
            return events

        return _run(_inner())

    # --- tests -------------------------------------------------------

    def test_emits_completed_with_result(self) -> None:
        """Happy path: queued → progress → completed."""
        gen = _make_generator()
        req = _req(prompt="test cat", steps=5)

        events = self._collect(gen, req)

        # Event types in order
        types = [e.type for e in events]
        assert types[0] == "queued", f"Expected 'queued' first, got {types}"
        assert "completed" in types, f"Expected 'completed' event, got {types}"

        # Find completed event
        completed = next(e for e in events if e.type == "completed")
        assert isinstance(completed, CompletedEvent)
        assert completed.result is not None
        assert isinstance(completed.result, GenerateResult)
        assert len(completed.result.images) > 0

    def test_progress_increases_monotonically(self) -> None:
        """ProgressEvent.percent goes 0→100 monotonically."""
        gen = _make_generator()
        req = _req(prompt="test cat", steps=10)

        events = self._collect(gen, req)
        progress_events = [e for e in events if isinstance(e, ProgressEvent)]

        assert len(progress_events) > 0, "Expected at least one progress event"

        percents = [ev.percent for ev in progress_events]
        for i in range(1, len(percents)):
            assert percents[i] >= percents[i - 1], (
                f"Percent decreased: {percents[i - 1]} → {percents[i]}"
            )

        # Final progress should be 100%
        assert percents[-1] >= 99.0, f"Last progress should be ~100%, got {percents[-1]}"

    def test_event_order_lifecycle(self) -> None:
        """Core lifecycle: queued → loading → generating → progress → saving → completed."""
        gen = _make_generator()
        req = _req(prompt="test", steps=3)

        events = self._collect(gen, req)
        types = [e.type for e in events]

        # Check the pipeline of key events
        assert "queued" in types
        assert "loading_model" in types
        assert "generating" in types
        assert "saving" in types
        assert "completed" in types

        # queued should be first
        assert types[0] == "queued"

        # progress should appear between generating and saving
        progress_idx = next(i for i, t in enumerate(types) if t == "progress")
        generating_idx = next(i for i, t in enumerate(types) if t == "generating")
        saving_idx = next(i for i, t in enumerate(types) if t == "saving")
        assert generating_idx < progress_idx, "Progress should come after generating"
        assert progress_idx < saving_idx, "Progress should come before saving"

    def test_queued_is_first_event(self) -> None:
        """The very first event must be 'queued'."""
        gen = _make_generator()
        req = _req(prompt="test", steps=1)

        events = self._collect(gen, req)
        assert events[0].type == "queued"

    def test_completed_has_result_with_metadata(self) -> None:
        """CompletedEvent.result has images, request, elapsed."""
        gen = _make_generator()
        req = _req(prompt="test", steps=5, seed=42)

        events = self._collect(gen, req)
        completed = next(e for e in events if isinstance(e, CompletedEvent))

        result = completed.result
        assert result is not None
        assert len(result.images) > 0
        assert result.request is req
        assert result.elapsed_seconds >= 0.0

        img = result.images[0]
        assert img.path.endswith(".png")
        assert img.seed == 42  # deterministic seed
        assert img.width == 512
        assert img.height == 512


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


class TestCancellation:
    """CancellationToken stops generation mid-stream and emits CancelledEvent."""

    def setup_method(self) -> None:
        ModelManager._instance = None
        ModelManager._initialized = False
        self._cleanup = _inject_fake_pipeline()

    def teardown_method(self) -> None:
        self._cleanup()

    def test_cancellation_emits_cancelled_event(self) -> None:
        """Cancelling mid-generation produces a CancelledEvent."""
        token = CancellationToken()
        gen = _make_generator()
        req = _req(prompt="test", steps=20, cancellation_token=token)

        async def run_with_cancel():
            events = []
            async for ev in gen.generate(req):
                events.append(ev)
                # Cancel after first few events
                if ev.type == "generating":
                    token.cancelled = True
            return events

        events = _run(run_with_cancel())
        types = [e.type for e in events]

        assert "cancelled" in types, f"Expected cancelled event, got {types}"
        assert "completed" not in types, "Should not complete when cancelled"

    def test_cancelled_event_is_last(self) -> None:
        """CancelledEvent should be the last event emitted."""
        token = CancellationToken()
        gen = _make_generator()
        req = _req(prompt="test", steps=20, cancellation_token=token)

        async def run_with_cancel():
            events = []
            async for ev in gen.generate(req):
                events.append(ev)
                if ev.type == "generating":
                    token.cancelled = True
            return events

        events = _run(run_with_cancel())
        assert events[-1].type == "cancelled"


# ---------------------------------------------------------------------------
# Pipeline reuse
# ---------------------------------------------------------------------------


class TestPipelineReuse:
    """Consecutive generations reuse the same pipeline object."""

    def setup_method(self) -> None:
        ModelManager._instance = None
        ModelManager._initialized = False
        self._cleanup = _inject_fake_pipeline()

    def teardown_method(self) -> None:
        self._cleanup()

    def test_consecutive_generations_same_model(self) -> None:
        """Two generate() calls with same model use the same pipeline."""
        settings = _make_settings()
        mm = ModelManager(settings)
        om = OutputManager(output_dir=settings.output_directory)
        gen = DiffusionGenerator(
            settings=settings, model_manager=mm, output_manager=om
        )
        req = _req(prompt="test", steps=3)

        # Get the underlying pipeline from the model manager
        pipe1 = mm.get_pipeline(req, settings)

        # Run first generation
        async def first():
            async for ev in gen.generate(req):
                if ev.type == "completed":
                    return ev.result

        result1 = _run(first())
        assert result1 is not None

        # Get pipeline again — should be the same object
        pipe2 = mm.get_pipeline(req, settings)
        assert pipe1 is pipe2, "Pipeline should be reused (same object)"

        # Run second generation
        async def second():
            async for ev in gen.generate(req):
                if ev.type == "completed":
                    return ev.result

        result2 = _run(second())
        assert result2 is not None

        # Both should have produced valid results
        assert len(result1.images) > 0
        assert len(result2.images) > 0

    def test_no_reload_on_scheduler_change(self) -> None:
        """Changing scheduler between gens does NOT reload the pipeline."""
        settings = _make_settings()
        mm = ModelManager(settings)
        om = OutputManager(output_dir=settings.output_directory)
        gen = DiffusionGenerator(
            settings=settings, model_manager=mm, output_manager=om
        )

        req1 = _req(prompt="test", steps=3, scheduler="euler")
        req2 = _req(prompt="test", steps=3, scheduler="dpmpp_2m")

        pipe1 = mm.get_pipeline(req1, settings)

        async def first():
            async for ev in gen.generate(req1):
                if ev.type == "completed":
                    return

        _run(first())

        pipe2 = mm.get_pipeline(req2, settings)
        assert pipe1 is pipe2, "Same pipeline, scheduler swapped in-place"

    def test_reload_on_vram_profile_change(self) -> None:
        """Changing vram_profile between gens DOES reload the pipeline."""
        settings = _make_settings()
        mm = ModelManager(settings)
        om = OutputManager(output_dir=settings.output_directory)
        gen = DiffusionGenerator(
            settings=settings, model_manager=mm, output_manager=om
        )

        req1 = _req(prompt="test", steps=3, vram_profile="fast")
        req2 = _req(prompt="test", steps=3, vram_profile="low")

        pipe1 = mm.get_pipeline(req1, settings)
        pipe2 = mm.get_pipeline(req2, settings)
        assert pipe1 is not pipe2, "Different pipeline (vram_profile changed)"
