from __future__ import annotations

from types import SimpleNamespace

from v_imagen_generator import VImagenGenerator


def _make_settings() -> SimpleNamespace:
    return SimpleNamespace(
        models_directory="",
        output_directory="",
        default_model="",
        torch_dtype="fp16",
        max_loras=2,
        auto_create_output_dir=True,
        models={},
        model_defaults={},
    )


class TestGeneratorConstruction:
    def test_from_settings(self) -> None:
        gen = VImagenGenerator(_make_settings())
        assert gen.settings is not None
        assert gen.model_manager is not None

    def test_get_model_info_when_not_loaded(self) -> None:
        gen = VImagenGenerator(_make_settings())
        info = gen.get_model_info()
        assert info["loaded"] is False

    def test_unload_model_no_error(self) -> None:
        """unload_model should not crash when no model is loaded."""
        gen = VImagenGenerator(_make_settings())
        gen.unload_model()
