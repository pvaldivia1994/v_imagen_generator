from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from v_imagen_generator.request import GenerateRequest


class OutputManager:
    def __init__(self, output_dir: str, auto_create: bool = True) -> None:
        self.output_dir = output_dir
        self.auto_create = auto_create
        self._counter = 0

    def save_image(
        self,
        image: Image.Image,
        filename_prefix: str = "image",
        metadata: Optional[Dict[str, Any]] = None,
        save_metadata_flag: bool = True,
    ) -> str:
        if self.auto_create:
            os.makedirs(self.output_dir, exist_ok=True)

        self._counter += 1
        filename = f"{filename_prefix}_{self._counter:04d}.png"
        filepath = os.path.join(self.output_dir, filename)

        png_info: Optional[PngInfo] = None
        if metadata and save_metadata_flag:
            png_info = self._build_png_info(metadata)

        image.save(filepath, "PNG", pnginfo=png_info)

        if metadata and save_metadata_flag:
            json_path = self._json_path(filepath)
            self._write_json(metadata, json_path)

        return filepath

    @staticmethod
    def build_metadata(
        request: GenerateRequest,
        model_info: Dict[str, Any],
        seed: int,
        width: int,
        height: int,
        reference_path: Optional[str] = None,
        reference_hash: Optional[str] = None,
        prompt_token_count: Optional[int] = None,
        negative_prompt_token_count: Optional[int] = None,
        prompt_chunk_count: Optional[int] = None,
        negative_prompt_chunk_count: Optional[int] = None,
        prompt_was_chunked: bool = False,
        negative_was_chunked: bool = False,
    ) -> Dict[str, Any]:
        meta: Dict[str, Any] = {
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt,
            "model": request.model or "",
            "model_type": model_info.get("model_type"),
            "model_family": model_info.get("model_family"),
            "seed": seed,
            "steps": request.steps,
            "cfg_scale": request.cfg_scale,
            "scheduler": request.scheduler,
            "sampler": request.sampler,
            "width": width,
            "height": height,
            "vram_profile": request.vram_profile,
            "loras": [{"path": l.path, "weight": l.weight} for l in (request.loras or [])],
            "prompt_token_count": prompt_token_count,
            "negative_prompt_token_count": negative_prompt_token_count,
            "prompt_chunk_count": prompt_chunk_count,
            "negative_prompt_chunk_count": negative_prompt_chunk_count,
            "prompt_was_chunked": prompt_was_chunked,
            "negative_was_chunked": negative_was_chunked,
            "created_at": datetime.now().isoformat(),
        }

        if request.reference_image is not None:
            meta["mode"] = "image_to_image"
            if reference_path:
                meta["reference_image"] = reference_path
            if reference_hash:
                meta["reference_image_hash"] = reference_hash
            meta["strength"] = request.strength
            meta["resize_mode"] = request.resize_mode
        else:
            meta["mode"] = "text_to_image"

        return meta

    @staticmethod
    def save_metadata_json(metadata: Dict[str, Any], path: str) -> str:
        json_path = OutputManager._json_path(path)
        OutputManager._write_json(metadata, json_path)
        return json_path

    @staticmethod
    def read_metadata(path: str) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _build_png_info(metadata: Dict[str, Any]) -> PngInfo:
        png_info = PngInfo()
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                png_info.add_text(str(key), str(value))
        return png_info

    @staticmethod
    def _json_path(png_path: str) -> str:
        return str(Path(png_path).with_suffix(".json"))

    @staticmethod
    def _write_json(metadata: Dict[str, Any], path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
