"""Tests for configuration loading, merging, and model resolution."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from v_imagen_generator.config import (
    MODEL_DEFAULTS,
    ConfigLoader,
    ImagenGeneratorSettings,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_config_dict() -> dict:
    return {
        "models_directory": "C:/AI/models/image",
        "output_directory": "C:/AI/outputs/images",
        "default_model": "dreamshaper-xl",
        "default_scheduler": "dpmpp_2m",
        "device": "cuda",
        "torch_dtype": "fp16",
        "vram_profile": "balanced",
        "max_loras": 2,
        "save_metadata": True,
        "auto_create_output_dir": True,
        "models": {
            "dreamshaper-xl": {
                "path": "C:/AI/models/image/dreamshaperXL.safetensors",
                "type": "sdxl",
            },
            "flux-schnell": {
                "path": "C:/AI/models/image/flux-schnell",
                "type": "flux",
            },
        },
        "model_defaults": {
            "sdxl": {"width": 1024, "height": 1024, "steps": 25, "cfg_scale": 7.0},
            "flux": {"width": 1024, "height": 1024, "steps": 4, "cfg_scale": 0.0},
        },
    }


@pytest.fixture
def sample_config_path(sample_config_dict: dict) -> str:
    """Write a sample config to a temp file and return its path."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as f:
        json.dump(sample_config_dict, f)
        tmp_path = f.name
    yield tmp_path
    os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# ImagenGeneratorSettings
# ---------------------------------------------------------------------------


class TestImagenGeneratorSettings:
    def test_default_construction(self) -> None:
        settings = ImagenGeneratorSettings()
        assert settings.models_directory == ""
        assert settings.output_directory == ""
        assert settings.device == "cuda"
        assert settings.torch_dtype == "fp16"
        assert settings.vram_profile == "balanced"
        assert settings.max_loras == 2
        assert settings.model_defaults["sdxl"]["width"] == 1024

    def test_model_defaults_are_independent(self) -> None:
        """Each instance gets its own copy of MODEL_DEFAULTS."""
        s1 = ImagenGeneratorSettings()
        s2 = ImagenGeneratorSettings()
        s1.model_defaults["sdxl"]["width"] = 999
        assert s2.model_defaults["sdxl"]["width"] == 1024


# ---------------------------------------------------------------------------
# ConfigLoader.load
# ---------------------------------------------------------------------------


class TestConfigLoaderLoad:
    def test_load_from_json(self, sample_config_path: str) -> None:
        settings = ConfigLoader.load(sample_config_path)
        assert settings.models_directory == "C:/AI/models/image"
        assert settings.output_directory == "C:/AI/outputs/images"
        assert settings.default_model == "dreamshaper-xl"
        assert settings.default_scheduler == "dpmpp_2m"
        assert settings.device == "cuda"
        assert settings.torch_dtype == "fp16"
        assert settings.vram_profile == "balanced"
        assert settings.save_metadata is True

    def test_load_models_dict(self, sample_config_path: str) -> None:
        settings = ConfigLoader.load(sample_config_path)
        assert "dreamshaper-xl" in settings.models
        assert settings.models["dreamshaper-xl"]["type"] == "sdxl"
        assert "flux-schnell" in settings.models
        assert settings.models["flux-schnell"]["type"] == "flux"

    def test_load_model_defaults(self, sample_config_path: str) -> None:
        settings = ConfigLoader.load(sample_config_path)
        assert settings.model_defaults["sdxl"]["width"] == 1024
        assert settings.model_defaults["flux"]["steps"] == 4
        assert settings.model_defaults["flux"]["cfg_scale"] == 0.0

    def test_load_non_existent_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            ConfigLoader.load("/nonexistent/config.json")


class TestWorkflowProfiles:
    def test_resolve_profile_by_family(self) -> None:
        profile = ConfigLoader.resolve_workflow_profile(None, "illustrious_sdxl")
        assert profile is not None
        assert profile.name == "illustrious_default"
        assert profile.width == 832
        assert profile.height == 1216

    def test_get_family_spec(self) -> None:
        spec = ConfigLoader.get_family_spec("pony_sdxl")
        assert spec is not None
        assert spec.model_type == "sdxl"
        assert spec.supports_clip_skip is True


# ---------------------------------------------------------------------------
# ConfigLoader.merge_json_cli
# ---------------------------------------------------------------------------


class TestConfigLoaderMerge:
    def test_cli_overrides_json(self, sample_config_path: str) -> None:
        overrides = {"device": "cpu", "vram_profile": "low", "torch_dtype": "bf16"}
        settings = ConfigLoader.merge_json_cli(sample_config_path, overrides)
        # CLI values win
        assert settings.device == "cpu"
        assert settings.vram_profile == "low"
        assert settings.torch_dtype == "bf16"
        # JSON values preserved
        assert settings.models_directory == "C:/AI/models/image"
        assert settings.default_model == "dreamshaper-xl"

    def test_empty_overrides(self, sample_config_path: str) -> None:
        settings = ConfigLoader.merge_json_cli(sample_config_path, {})
        assert settings.device == "cuda"

    def test_unknown_keys_in_overrides(self, sample_config_path: str) -> None:
        """Unknown keys in the overrides dict are silently ignored by
        the dataclass constructor (they raise TypeError)."""
        with pytest.raises(TypeError):
            ConfigLoader.merge_json_cli(
                sample_config_path, {"nonexistent_key": "value"}
            )


# ---------------------------------------------------------------------------
# Torch dtype resolution
# ---------------------------------------------------------------------------


class TestTorchDtypeResolution:
    def test_resolve_valid(self) -> None:
        assert ConfigLoader.resolve_torch_dtype("fp16") == "torch.float16"
        assert ConfigLoader.resolve_torch_dtype("bf16") == "torch.bfloat16"
        assert ConfigLoader.resolve_torch_dtype("fp32") == "torch.float32"

    def test_resolve_invalid_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown torch_dtype"):
            ConfigLoader.resolve_torch_dtype("fp64")


# ---------------------------------------------------------------------------
# MODEL_DEFAULTS
# ---------------------------------------------------------------------------


class TestModelDefaults:
    def test_sdxl_defaults(self) -> None:
        assert MODEL_DEFAULTS["sdxl"]["width"] == 1024
        assert MODEL_DEFAULTS["sdxl"]["height"] == 1024

    def test_flux_defaults(self) -> None:
        assert MODEL_DEFAULTS["flux"]["steps"] == 4
        assert MODEL_DEFAULTS["flux"]["cfg_scale"] == 0.0

    def test_sd15_defaults(self) -> None:
        assert MODEL_DEFAULTS["sd15"]["width"] == 512
        assert MODEL_DEFAULTS["sd15"]["height"] == 512
        assert MODEL_DEFAULTS["sd15"]["cfg_scale"] == 7.5


# ---------------------------------------------------------------------------
# Model resolution precedence
# ---------------------------------------------------------------------------


class TestModelResolution:
    def make_settings(self) -> ImagenGeneratorSettings:
        return ImagenGeneratorSettings(
            models_directory="C:/models",
            default_model="dreamshaper-xl",
            models={
                "dreamshaper-xl": {
                    "path": "C:/models/dreamshaperXL.safetensors",
                    "type": "sdxl",
                },
                "flux-schnell": {
                    "path": "C:/models/flux-schnell",
                    "type": "flux",
                },
            },
        )

    def test_model_path_takes_precedence(self) -> None:
        """request.model_path > everything else."""
        settings = self.make_settings()
        result = ConfigLoader.resolve_model_path(
            settings,
            model_name="dreamshaper-xl",
            model_path="/direct/path/model.safetensors",
        )
        assert result == "/direct/path/model.safetensors"

    def test_model_name_lookup(self) -> None:
        """request.model resolves via settings.models."""
        settings = self.make_settings()
        result = ConfigLoader.resolve_model_path(
            settings, model_name="flux-schnell"
        )
        assert result == "C:/models/flux-schnell"

    def test_default_model_fallback(self) -> None:
        """Neither model_path nor model → use default_model."""
        settings = self.make_settings()
        result = ConfigLoader.resolve_model_path(settings)
        assert result == "C:/models/dreamshaperXL.safetensors"

    def test_no_match_returns_none(self) -> None:
        """No model_path, no matching model_name, no default_model."""
        settings = ImagenGeneratorSettings()
        result = ConfigLoader.resolve_model_path(
            settings, model_name="unknown-model"
        )
        assert result is None
