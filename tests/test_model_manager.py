"""Tests for ModelManager: PipelineKey, cache hit/miss, scheduler/LoRA hot-swap.

All tests run without GPU by patching torch.cuda.is_available and using
FakePipeline instead of real model files.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.fake_pipeline import FakePipeline
from v_imagen_generator.model_manager import (
    PIPELINE_MAP,
    ModelManager,
    PipelineKey,
)
from v_imagen_generator.request import GenerateRequest, LoraRequest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def reset_model_manager() -> None:
    """Reset the singleton between tests so state doesn't leak."""
    ModelManager._instance = None
    ModelManager._initialized = False


@pytest.fixture
def mock_settings() -> SimpleNamespace:
    """Minimal settings object for testing."""
    return SimpleNamespace(
        models_directory="",
        output_directory="/tmp/out",
        default_model="",
        torch_dtype="fp16",
        max_loras=2,
        auto_create_output_dir=True,
        models={},
        model_defaults={},
    )


@pytest.fixture(autouse=True)
def no_gpu() -> None:
    """Prevent any CUDA calls during tests."""
    with patch("torch.cuda.is_available", return_value=False):
        yield


@pytest.fixture(autouse=True)
def fake_pipeline_classes() -> None:
    """Replace real pipeline classes with FakePipeline in PIPELINE_MAP.

    Also adds ``from_single_file`` and ``from_pretrained`` classmethods
    so that ModelManager._load can call them.
    """

    def _from_single_file(cls, *args, **kwargs):
        return cls(*args, **kwargs)

    def _from_pretrained(cls, *args, **kwargs):
        return cls(*args, **kwargs)

    FakePipeline.from_single_file = classmethod(_from_single_file)
    FakePipeline.from_pretrained = classmethod(_from_pretrained)

    with patch.dict(PIPELINE_MAP, {"sd15": FakePipeline, "sdxl": FakePipeline}):
        yield


@pytest.fixture
def file_exists() -> None:
    """Make os.path.isfile return True so model loading proceeds.

    Without this, _load will bail early when checking if model_path
    is a file that exists.
    """
    with patch("os.path.isfile", return_value=True):
        yield


# ---------------------------------------------------------------------------
# PipelineKey
# ---------------------------------------------------------------------------


class TestPipelineKey:
    """Frozen dataclass equality and hashing."""

    def test_equal(self) -> None:
        k1 = PipelineKey("/m.safetensors", "sd15", "fp16", "balanced", False)
        k2 = PipelineKey("/m.safetensors", "sd15", "fp16", "balanced", False)
        assert k1 == k2
        assert hash(k1) == hash(k2)

    def test_not_equal_different_path(self) -> None:
        k1 = PipelineKey("/a.safetensors", "sd15", "fp16", "balanced", False)
        k2 = PipelineKey("/b.safetensors", "sd15", "fp16", "balanced", False)
        assert k1 != k2

    def test_not_equal_different_type(self) -> None:
        k1 = PipelineKey("/m.safetensors", "sd15", "fp16", "balanced", False)
        k2 = PipelineKey("/m.safetensors", "sdxl", "fp16", "balanced", False)
        assert k1 != k2

    def test_not_equal_different_precision(self) -> None:
        k1 = PipelineKey("/m.safetensors", "sd15", "fp16", "balanced", False)
        k2 = PipelineKey("/m.safetensors", "sd15", "bf16", "balanced", False)
        assert k1 != k2

    def test_not_equal_different_vram(self) -> None:
        k1 = PipelineKey("/m.safetensors", "sd15", "fp16", "fast", False)
        k2 = PipelineKey("/m.safetensors", "sd15", "fp16", "low", False)
        assert k1 != k2

    def test_not_equal_different_tiny_vae(self) -> None:
        k1 = PipelineKey("/m.safetensors", "sd15", "fp16", "balanced", False)
        k2 = PipelineKey("/m.safetensors", "sd15", "fp16", "balanced", True)
        assert k1 != k2


class TestFamilyResolution:
    def test_model_family_passthrough(self, mock_settings: SimpleNamespace) -> None:
        mm = ModelManager(mock_settings)
        req = GenerateRequest(
            prompt="test",
            model_path="/models/anything.safetensors",
            model_family="illustrious_sdxl",
        )
        family = mm._resolve_model_family(req, req.model_path, mock_settings)
        assert family == "illustrious_sdxl"

    def test_pony_filename_maps_to_family(self, mock_settings: SimpleNamespace) -> None:
        mm = ModelManager(mock_settings)
        req = GenerateRequest(prompt="test", model_path="/models/PonyMix.safetensors")
        family = mm._resolve_model_family(req, req.model_path, mock_settings)
        assert family == "pony_sdxl"


# ---------------------------------------------------------------------------
# Cache hit / miss
# ---------------------------------------------------------------------------


class TestCacheHitMiss:
    """Verify that ModelManager reuses or reloads pipelines as expected."""

    def test_cache_hit_same_params(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """Same model_path + type → same pipeline object returned."""
        mm = ModelManager(mock_settings)
        req1 = GenerateRequest(prompt="test", model_path="/model.safetensors")
        req2 = GenerateRequest(prompt="test", model_path="/model.safetensors")

        p1 = mm.get_pipeline(req1, mock_settings)
        p2 = mm.get_pipeline(req2, mock_settings)

        assert p1 is p2

    def test_cache_miss_different_path(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """Different model_path → different pipeline object."""
        mm = ModelManager(mock_settings)
        req1 = GenerateRequest(prompt="test", model_path="/model_a.safetensors")
        req2 = GenerateRequest(prompt="test", model_path="/model_b.safetensors")

        p1 = mm.get_pipeline(req1, mock_settings)
        p2 = mm.get_pipeline(req2, mock_settings)

        assert p1 is not p2

    def test_cache_miss_different_vram_profile(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """Different vram_profile → full reload."""
        mm = ModelManager(mock_settings)
        req1 = GenerateRequest(
            prompt="test", model_path="/model.safetensors", vram_profile="fast"
        )
        req2 = GenerateRequest(
            prompt="test", model_path="/model.safetensors", vram_profile="low"
        )

        p1 = mm.get_pipeline(req1, mock_settings)
        p2 = mm.get_pipeline(req2, mock_settings)

        assert p1 is not p2

    def test_cache_reuse_across_consecutive(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """Three calls with same params → same object, no reload."""
        mm = ModelManager(mock_settings)
        req = GenerateRequest(prompt="test", model_path="/model.safetensors")

        p1 = mm.get_pipeline(req, mock_settings)
        p2 = mm.get_pipeline(req, mock_settings)
        p3 = mm.get_pipeline(req, mock_settings)

        assert p1 is p2 is p3

    def test_cache_miss_after_unload(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """After unload, next request triggers a reload."""
        mm = ModelManager(mock_settings)
        req = GenerateRequest(prompt="test", model_path="/model.safetensors")

        p1 = mm.get_pipeline(req, mock_settings)
        mm.unload_current()
        p2 = mm.get_pipeline(req, mock_settings)

        assert p1 is not p2


class TestVramProfiles:
    def test_balanced_does_not_enable_slicing(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """Balanced should stay close to ComfyUI speed and avoid slicing."""
        mm = ModelManager(mock_settings)
        req = GenerateRequest(
            prompt="test",
            model_path="/model.safetensors",
            vram_profile="balanced",
        )

        pipe = mm.get_pipeline(req, mock_settings)
        assert getattr(pipe, "attention_slicing_enabled", 0) == 0
        assert getattr(pipe, "vae_slicing_enabled", 0) == 0
        assert getattr(pipe, "cpu_offload_enabled", 0) == 0

    def test_low_enables_slicing_and_offload(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """Low VRAM mode should still use the slower memory-saving path."""
        mm = ModelManager(mock_settings)
        req = GenerateRequest(
            prompt="test",
            model_path="/model.safetensors",
            vram_profile="low",
        )

        pipe = mm.get_pipeline(req, mock_settings)
        assert getattr(pipe, "attention_slicing_enabled", 0) >= 1
        assert getattr(pipe, "vae_slicing_enabled", 0) >= 1
        assert getattr(pipe, "cpu_offload_enabled", 0) == 0


# ---------------------------------------------------------------------------
# Scheduler hot-swap
# ---------------------------------------------------------------------------


class TestSchedulerHotSwap:
    """Scheduler changes happen in-place without reloading the model."""

    def test_scheduler_change_in_place(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """Different scheduler → same pipeline, scheduler attribute changed."""
        mm = ModelManager(mock_settings)

        req1 = GenerateRequest(
            prompt="test", model_path="/model.safetensors", scheduler="euler"
        )
        req2 = GenerateRequest(
            prompt="test", model_path="/model.safetensors", scheduler="dpmpp_2m"
        )

        p1 = mm.get_pipeline(req1, mock_settings)
        scheduler_before = id(p1.scheduler)

        p2 = mm.get_pipeline(req2, mock_settings)

        # Same pipeline object
        assert p1 is p2
        # Scheduler instance changed
        assert id(p1.scheduler) != scheduler_before
        # Call count should be 1 (no reload)
        assert p1.call_count == 0  # pipeline.__call__ not invoked yet

    def test_scheduler_same_no_op(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """Same scheduler → no change."""
        mm = ModelManager(mock_settings)
        req = GenerateRequest(
            prompt="test", model_path="/model.safetensors", scheduler="euler"
        )

        p1 = mm.get_pipeline(req, mock_settings)
        scheduler_before = id(p1.scheduler)

        p2 = mm.get_pipeline(req, mock_settings)

        assert p1 is p2
        assert id(p1.scheduler) == scheduler_before


# ---------------------------------------------------------------------------
# LoRA unload / reload
# ---------------------------------------------------------------------------


class TestLoraHotSwap:
    """LoRA changes trigger unload + reload in-place, not a full model reload."""

    def test_lora_unload_reload(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """Different loras → unload_lora_weights called, same pipeline."""
        mm = ModelManager(mock_settings)

        req1 = GenerateRequest(
            prompt="test",
            model_path="/model.safetensors",
            loras=[LoraRequest(path="/lora1.safetensors", weight=0.8)],
        )
        req2 = GenerateRequest(
            prompt="test",
            model_path="/model.safetensors",
            loras=[LoraRequest(path="/lora2.safetensors", weight=0.5)],
        )

        p1 = mm.get_pipeline(req1, mock_settings)
        p2 = mm.get_pipeline(req2, mock_settings)

        # Same pipeline object (cache hit)
        assert p1 is p2
        # unload_lora_weights was called
        assert p2.unload_lora_count >= 1
        # The loaded loras list should have been updated
        assert len(p2.loaded_loras) == 1
        assert p2.loaded_loras[0]["path"] == "/lora2.safetensors"

    def test_lora_clear_when_empty(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """Previous loras → empty list → unload_lora_weights called, no adapters."""
        mm = ModelManager(mock_settings)

        req1 = GenerateRequest(
            prompt="test",
            model_path="/model.safetensors",
            loras=[LoraRequest(path="/lora1.safetensors")],
        )
        req2 = GenerateRequest(
            prompt="test",
            model_path="/model.safetensors",
            loras=[],  # no loras this time
        )

        p1 = mm.get_pipeline(req1, mock_settings)
        p2 = mm.get_pipeline(req2, mock_settings)

        assert p1 is p2
        # unload was called at least once (during req2)
        assert p2.unload_lora_count >= 1
        # No adapters should be loaded now
        assert len(p2.loaded_loras) == 0

    def test_lora_same_list_no_op(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        """Same loras list → no unload/reload cycle."""
        mm = ModelManager(mock_settings)
        loras = [LoraRequest(path="/lora1.safetensors", weight=0.8)]

        req1 = GenerateRequest(
            prompt="test", model_path="/model.safetensors", loras=loras
        )
        req2 = GenerateRequest(
            prompt="test", model_path="/model.safetensors", loras=list(loras)
        )

        p1 = mm.get_pipeline(req1, mock_settings)
        unload_before = p1.unload_lora_count  # count from _load

        p2 = mm.get_pipeline(req2, mock_settings)
        assert p1 is p2
        # unload_lora_weights should NOT have been called again
        assert p2.unload_lora_count == unload_before


# ---------------------------------------------------------------------------
# Model info
# ---------------------------------------------------------------------------


class TestGetCurrentInfo:
    def test_when_not_loaded(self, mock_settings: SimpleNamespace) -> None:
        mm = ModelManager(mock_settings)
        info = mm.get_current_info()
        assert info["loaded"] is False

    def test_when_loaded(
        self, mock_settings: SimpleNamespace, file_exists: None
    ) -> None:
        mm = ModelManager(mock_settings)
        req = GenerateRequest(prompt="test", model_path="/model.safetensors")
        mm.get_pipeline(req, mock_settings)

        info = mm.get_current_info()
        assert info["loaded"] is True
        assert info["model_path"] is not None
        assert info["model_type"] is not None
        assert info["scheduler"] is not None
