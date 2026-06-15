from __future__ import annotations

import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from tests.fake_pipeline import FakePipeline
from v_imagen_generator.generator import DiffusionGenerator
from v_imagen_generator.model_manager import PIPELINE_MAP, ModelManager
from v_imagen_generator.output import OutputManager
from v_imagen_generator.request import GenerateRequest
from v_imagen_generator.result import GenerateResult


def _make_settings(**overrides) -> SimpleNamespace:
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
    if settings is None:
        settings = _make_settings()
    mm = ModelManager(settings)
    om = OutputManager(
        output_dir=settings.output_directory,
        auto_create=getattr(settings, "auto_create_output_dir", True),
    )
    return DiffusionGenerator(settings=settings, model_manager=mm, output_manager=om)


def _req(**kwargs) -> GenerateRequest:
    overrides = dict(model_path="/test/model.safetensors")
    overrides.update(kwargs)
    return GenerateRequest(**overrides)


class TestGeneration:
    def setup_method(self) -> None:
        ModelManager._instance = None
        ModelManager._initialized = False
        self._cleanup = _inject_fake_pipeline()

    def teardown_method(self) -> None:
        self._cleanup()

    def test_generate_returns_result_with_images(self) -> None:
        gen = _make_generator()
        req = _req(prompt="test cat", steps=5)

        result = gen.generate(req)

        assert isinstance(result, GenerateResult)
        assert len(result.images) > 0
        assert result.request is req
        assert result.elapsed_seconds >= 0.0

    def test_generate_with_seed(self) -> None:
        gen = _make_generator()
        req = _req(prompt="test", steps=5, seed=42)

        result = gen.generate(req)

        assert result.images[0].seed == 42

    def test_progress_callback_fires(self) -> None:
        gen = _make_generator()
        req = _req(prompt="test cat", steps=10)

        progress_steps = []

        def on_progress(step, total_steps, percent, message):
            progress_steps.append((step, total_steps, percent))

        result = gen.generate(req, on_progress=on_progress)

        assert result is not None
        assert len(progress_steps) == 10, f"Expected 10 progress calls, got {len(progress_steps)}"

    def test_progress_increases_monotonically(self) -> None:
        gen = _make_generator()
        req = _req(prompt="test cat", steps=10)

        percents = []

        def on_progress(step, total_steps, percent, message):
            percents.append(percent)

        gen.generate(req, on_progress=on_progress)

        assert len(percents) > 0
        for i in range(1, len(percents)):
            assert percents[i] >= percents[i - 1], (
                f"Percent decreased: {percents[i - 1]} -> {percents[i]}"
            )
        assert percents[-1] >= 99.0

    def test_long_prompt_is_chunked_not_truncated(self) -> None:
        gen = _make_generator()
        long_prompt = " ".join([f"detail{i}" for i in range(180)])
        req = _req(prompt=long_prompt, steps=3)

        result = gen.generate(req)
        metadata = result.images[0].metadata

        assert metadata["prompt_token_count"] >= 180
        assert metadata["prompt_chunk_count"] > 1
        assert metadata["prompt_was_chunked"] is True


class TestPipelineReuse:
    def setup_method(self) -> None:
        ModelManager._instance = None
        ModelManager._initialized = False
        self._cleanup = _inject_fake_pipeline()

    def teardown_method(self) -> None:
        self._cleanup()

    def test_consecutive_generations_same_model(self) -> None:
        settings = _make_settings()
        mm = ModelManager(settings)
        om = OutputManager(output_dir=settings.output_directory)
        gen = DiffusionGenerator(
            settings=settings, model_manager=mm, output_manager=om
        )
        req = _req(prompt="test", steps=3)

        pipe1 = mm.get_pipeline(req, settings)
        result1 = gen.generate(req)
        assert result1 is not None

        pipe2 = mm.get_pipeline(req, settings)
        assert pipe1 is pipe2

        result2 = gen.generate(req)
        assert result2 is not None
        assert len(result1.images) > 0
        assert len(result2.images) > 0

    def test_no_reload_on_scheduler_change(self) -> None:
        settings = _make_settings()
        mm = ModelManager(settings)
        om = OutputManager(output_dir=settings.output_directory)
        gen = DiffusionGenerator(
            settings=settings, model_manager=mm, output_manager=om
        )

        req1 = _req(prompt="test", steps=3, scheduler="euler")
        req2 = _req(prompt="test", steps=3, scheduler="dpmpp_2m")

        pipe1 = mm.get_pipeline(req1, settings)
        gen.generate(req1)
        pipe2 = mm.get_pipeline(req2, settings)
        assert pipe1 is pipe2

    def test_reload_on_vram_profile_change(self) -> None:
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
        assert pipe1 is not pipe2
