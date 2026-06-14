"""Tests for request dataclasses: GenerateRequest, LoraRequest, CancellationToken."""

from __future__ import annotations

import pytest

from v_imagen_generator.request import CancellationToken, GenerateRequest, LoraRequest


class TestCancellationToken:
    """CancellationToken defaults and mutation."""

    def test_default_cancelled_is_false(self) -> None:
        token = CancellationToken()
        assert token.cancelled is False

    def test_can_set_cancelled(self) -> None:
        token = CancellationToken()
        token.cancelled = True
        assert token.cancelled is True


class TestLoraRequest:
    """LoraRequest dataclass construction."""

    def test_minimal(self) -> None:
        lora = LoraRequest(path="/some/lora.safetensors")
        assert lora.path == "/some/lora.safetensors"
        assert lora.weight == 1.0
        assert lora.adapter_name is None

    def test_full(self) -> None:
        lora = LoraRequest(
            path="/path/to/lora.safetensors",
            weight=0.75,
            adapter_name="my-style",
        )
        assert lora.weight == 0.75
        assert lora.adapter_name == "my-style"


class TestGenerateRequestValidation:
    """GenerateRequest field validation in __post_init__."""

    def test_empty_prompt_raises(self) -> None:
        with pytest.raises(ValueError, match="prompt must not be empty"):
            GenerateRequest(prompt="")

    def test_whitespace_only_prompt_raises(self) -> None:
        with pytest.raises(ValueError, match="prompt must not be empty"):
            GenerateRequest(prompt="   \t\n  ")

    def test_valid_request_succeeds(self) -> None:
        req = GenerateRequest(prompt="a cat")
        assert req.prompt == "a cat"
        assert req.width == 512
        assert req.height == 512
        assert req.steps == 25
        assert req.cfg_scale == 7.0
        assert req.scheduler == "euler"
        assert req.batch_size == 1
        assert req.vram_profile == "balanced"
        assert req.save_metadata is True
        assert req.return_pil is False
        assert req.cancellation_token is None
        assert req.loras == []

    def test_default_values(self) -> None:
        """Check that all optional fields have expected defaults."""
        req = GenerateRequest(prompt="test")
        assert req.negative_prompt is None
        assert req.model is None
        assert req.model_path is None
        assert req.seed is None
        assert req.output_dir is None
        assert req.filename_prefix == "image"

    def test_batch_size_gt_1_with_flux_raises(self) -> None:
        with pytest.raises(
            ValueError, match="batch_size > 1 is not supported with FLUX"
        ):
            GenerateRequest(prompt="test", model="flux-schnell", batch_size=2)

    def test_batch_size_gt_1_with_xl_no_fast_raises(self) -> None:
        with pytest.raises(
            ValueError, match="batch_size > 1 with SDXL/XL models"
        ):
            GenerateRequest(
                prompt="test",
                model="dreamshaper-xl",
                batch_size=2,
                vram_profile="balanced",
            )

    def test_batch_size_gt_1_with_xl_fast_allowed(self) -> None:
        """SDXL + batch_size > 1 is allowed when vram_profile='fast'."""
        req = GenerateRequest(
            prompt="test",
            model="sdxl-turbo",
            batch_size=2,
            vram_profile="fast",
        )
        assert req.batch_size == 2
        assert req.vram_profile == "fast"

    def test_batch_size_1_always_allowed(self) -> None:
        """batch_size=1 never triggers validation errors."""
        req = GenerateRequest(prompt="test", model="flux-schnell", batch_size=1)
        assert req.batch_size == 1

    def test_cancellation_token_passthrough(self) -> None:
        """CancellationToken is stored and shared by reference."""
        token = CancellationToken()
        req = GenerateRequest(prompt="test", cancellation_token=token)
        assert req.cancellation_token is token
        token.cancelled = True
        assert req.cancellation_token.cancelled is True

    def test_loras_passthrough(self) -> None:
        loras = [
            LoraRequest(path="/a.safetensors", weight=0.5),
            LoraRequest(path="/b.safetensors", weight=0.8),
        ]
        req = GenerateRequest(prompt="test", loras=loras)
        assert len(req.loras) == 2
        assert req.loras[0].weight == 0.5
        assert req.loras[1].path == "/b.safetensors"
