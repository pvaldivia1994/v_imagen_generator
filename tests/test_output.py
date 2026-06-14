"""Tests for OutputManager: file saving, PNG metadata, JSON sidecar."""
from __future__ import annotations

import json
import os
import tempfile

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngImageFile

from v_imagen_generator.output import OutputManager


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_output_dir() -> str:
    """Create a temporary directory for output files."""
    d = tempfile.mkdtemp(prefix="v_imagen_test_")
    yield d
    # Cleanup after test
    for root, _dirs, files in os.walk(d, topdown=False):
        for name in files:
            os.remove(os.path.join(root, name))


@pytest.fixture
def sample_image() -> Image.Image:
    """Return a small RGB image for testing."""
    return Image.new("RGB", (64, 64), color=(128, 64, 32))


@pytest.fixture
def sample_metadata() -> dict:
    return {
        "prompt": "a cat",
        "negative_prompt": None,
        "model": "dreamshaper-xl",
        "model_path": "C:/models/dreamshaperXL.safetensors",
        "model_type": "sdxl",
        "seed": 42,
        "steps": 25,
        "cfg_scale": 7.0,
        "scheduler": "euler",
        "width": 512,
        "height": 512,
        "loras": [],
        "vram_profile": "balanced",
        "created_at": "2026-06-14T12:00:00",
    }


# ---------------------------------------------------------------------------
# OutputManager — save_image
# ---------------------------------------------------------------------------


class TestSaveImage:
    def test_saves_png_file(self, tmp_output_dir: str, sample_image: Image.Image) -> None:
        manager = OutputManager(tmp_output_dir)
        path = manager.save_image(sample_image)
        assert os.path.isfile(path)
        assert path.endswith(".png")

    def test_auto_creates_directory(self, sample_image: Image.Image) -> None:
        nested_dir = os.path.join(tempfile.gettempdir(), "v_imagen_test_nested", "subdir")
        try:
            manager = OutputManager(nested_dir, auto_create=True)
            path = manager.save_image(sample_image)
            assert os.path.isfile(path)
        finally:
            # Cleanup
            for root, _dirs, files in os.walk(
                os.path.dirname(nested_dir), topdown=False
            ):
                for name in files:
                    os.remove(os.path.join(root, name))
                try:
                    os.rmdir(root)
                except OSError:
                    pass

    def test_auto_incrementing_filename(self, tmp_output_dir: str, sample_image: Image.Image) -> None:
        manager = OutputManager(tmp_output_dir)
        p1 = manager.save_image(sample_image, filename_prefix="img")
        p2 = manager.save_image(sample_image, filename_prefix="img")
        assert "img_0001.png" in p1
        assert "img_0002.png" in p2

    def test_custom_filename_prefix(self, tmp_output_dir: str, sample_image: Image.Image) -> None:
        manager = OutputManager(tmp_output_dir)
        path = manager.save_image(sample_image, filename_prefix="myart")
        assert "myart_0001.png" in path


class TestSaveImageWithMetadata:
    def test_writes_json_sidecar(
        self, tmp_output_dir: str, sample_image: Image.Image, sample_metadata: dict
    ) -> None:
        manager = OutputManager(tmp_output_dir)
        png_path = manager.save_image(sample_image, metadata=sample_metadata)
        json_path = png_path.replace(".png", ".json")
        assert os.path.isfile(json_path)

        with open(json_path, "r", encoding="utf-8") as f:
            written = json.load(f)
        assert written["prompt"] == "a cat"
        assert written["seed"] == 42

    def test_embeds_png_metadata(
        self, tmp_output_dir: str, sample_image: Image.Image, sample_metadata: dict
    ) -> None:
        manager = OutputManager(tmp_output_dir)
        png_path = manager.save_image(sample_image, metadata=sample_metadata)

        # Read back PNG metadata
        with Image.open(png_path) as img:
            png_info = img.text or {}

        assert png_info.get("prompt") == "a cat"
        assert png_info.get("seed") == "42"
        assert png_info.get("steps") == "25"

    def test_metadata_skip_when_flag_false(
        self, tmp_output_dir: str, sample_image: Image.Image, sample_metadata: dict
    ) -> None:
        manager = OutputManager(tmp_output_dir)
        png_path = manager.save_image(
            sample_image, metadata=sample_metadata, save_metadata_flag=False
        )
        json_path = png_path.replace(".png", ".json")

        # No JSON sidecar
        assert not os.path.isfile(json_path)

        # No PNG tEXt chunks
        with Image.open(png_path) as img:
            assert img.text == {}

    def test_metadata_round_trip(
        self, tmp_output_dir: str, sample_image: Image.Image, sample_metadata: dict
    ) -> None:
        manager = OutputManager(tmp_output_dir)
        png_path = manager.save_image(sample_image, metadata=sample_metadata)
        json_path = png_path.replace(".png", ".json")

        read_back = OutputManager.read_metadata(json_path)
        assert read_back["prompt"] == "a cat"
        assert read_back["seed"] == 42
        assert read_back["loras"] == []

    def test_negative_prompt_is_null(
        self, tmp_output_dir: str, sample_image: Image.Image
    ) -> None:
        """Spec R3: negative_prompt is null when not provided."""
        meta = OutputManager.build_metadata(
            prompt="test",
            negative_prompt=None,
            model="test-model",
            model_path="/p.safetensors",
            model_type="sdxl",
            seed=1,
            steps=25,
            cfg_scale=7.0,
            scheduler="euler",
            width=512,
            height=512,
        )
        manager = OutputManager(tmp_output_dir)
        png_path = manager.save_image(sample_image, metadata=meta)
        json_path = png_path.replace(".png", ".json")

        with open(json_path, "r", encoding="utf-8") as f:
            written = json.load(f)
        assert written["negative_prompt"] is None


# ---------------------------------------------------------------------------
# OutputManager — build_metadata
# ---------------------------------------------------------------------------


class TestBuildMetadata:
    def test_builds_standard_dict(self) -> None:
        meta = OutputManager.build_metadata(
            prompt="a castle",
            negative_prompt="ruins",
            model="dreamshaper-xl",
            model_path="/models/model.safetensors",
            model_type="sdxl",
            seed=123,
            steps=30,
            cfg_scale=7.5,
            scheduler="dpmpp_2m",
            width=1024,
            height=1024,
            loras=[{"path": "/lora.safetensors", "weight": 0.8}],
            vram_profile="balanced",
        )
        assert meta["prompt"] == "a castle"
        assert meta["seed"] == 123
        assert meta["loras"] == [{"path": "/lora.safetensors", "weight": 0.8}]
        assert "created_at" in meta

    def test_empty_loras(self) -> None:
        meta = OutputManager.build_metadata(
            prompt="test", negative_prompt=None, model="", model_path="",
            model_type="", seed=0, steps=20, cfg_scale=7.0, scheduler="euler",
            width=512, height=512,
        )
        assert meta["loras"] == []


# ---------------------------------------------------------------------------
# OutputManager — save_metadata_json
# ---------------------------------------------------------------------------


class TestSaveMetadataJson:
    def test_writes_json_from_png_path(
        self, tmp_output_dir: str, sample_metadata: dict
    ) -> None:
        png_path = os.path.join(tmp_output_dir, "test.png")
        # Create a dummy PNG so the path exists (method only needs path, not file)
        Image.new("RGB", (1, 1)).save(png_path)

        result_path = OutputManager.save_metadata_json(sample_metadata, png_path)
        assert result_path == png_path.replace(".png", ".json")
        assert os.path.isfile(result_path)

        with open(result_path, "r", encoding="utf-8") as f:
            written = json.load(f)
        assert written["prompt"] == "a cat"
