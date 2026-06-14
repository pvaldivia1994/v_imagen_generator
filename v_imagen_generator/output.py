"""Output management — save images with PNG metadata and JSON sidecar.

Usage::

    manager = OutputManager("C:/AI/outputs")
    path = manager.save_image(pil_image, metadata={...})
    # -> C:/AI/outputs/image_0001.png
    # -> C:/AI/outputs/image_0001.json
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
from PIL.PngImagePlugin import PngInfo


class OutputManager:
    """Manages saving generated images with metadata.

    Attributes:
        output_dir: Base directory for saved images.
        auto_create: If ``True``, create ``output_dir`` on first save.
        _counter: Auto-incrementing counter for unique filenames.
    """

    def __init__(self, output_dir: str, auto_create: bool = True) -> None:
        self.output_dir = output_dir
        self.auto_create = auto_create
        self._counter = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_image(
        self,
        image: Image.Image,
        filename_prefix: str = "image",
        metadata: Optional[Dict[str, Any]] = None,
        save_metadata_flag: bool = True,
    ) -> str:
        """Save a PIL image to disk with optional metadata.

        Args:
            image: The PIL ``Image`` to save.
            filename_prefix: Prefix for the output filename.
            metadata: Dict of generation parameters to embed.
            save_metadata_flag: If ``False``, skip all metadata writing.

        Returns:
            Absolute path to the saved PNG file.
        """
        if self.auto_create:
            os.makedirs(self.output_dir, exist_ok=True)

        self._counter += 1
        filename = f"{filename_prefix}_{self._counter:04d}.png"
        filepath = os.path.join(self.output_dir, filename)

        # Build PNG metadata (tEXt chunks)
        png_info: Optional[PngInfo] = None
        if metadata and save_metadata_flag:
            png_info = self._build_png_info(metadata)

        image.save(filepath, "PNG", pnginfo=png_info)

        # Write JSON sidecar
        if metadata and save_metadata_flag:
            json_path = self._json_path(filepath)
            self._write_json(metadata, json_path)

        return filepath

    @staticmethod
    def save_metadata_json(metadata: Dict[str, Any], path: str) -> str:
        """Write a metadata dict as a JSON file alongside a PNG.

        Args:
            metadata: Dict to serialise.
            path: PNG file path; the JSON will use the same basename.

        Returns:
            Path to the written JSON file.
        """
        json_path = OutputManager._json_path(path)
        OutputManager._write_json(metadata, json_path)
        return json_path

    @staticmethod
    def read_metadata(path: str) -> Dict[str, Any]:
        """Read a JSON sidecar and return its contents as a dict.

        Implements spec R4 — Metadata Round-Trip.

        Args:
            path: Path to the ``.json`` sidecar file.

        Returns:
            Deserialised metadata dict.
        """
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def build_metadata(
        prompt: str,
        negative_prompt: Optional[str],
        model: str,
        model_path: str,
        model_type: str,
        seed: int,
        steps: int,
        cfg_scale: float,
        width: int,
        height: int,
        scheduler: str = "normal",
        sampler: str = "euler",
        loras: Optional[List[Dict[str, Any]]] = None,
        vram_profile: str = "balanced",
        mode: str = "text_to_image",
        reference_path: Optional[str] = None,
        reference_hash: Optional[str] = None,
        strength: Optional[float] = None,
        resize_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build the standard generation metadata dict.

        This dict is used for both PNG embedding and the JSON sidecar,
        matching the schema defined in the image-metadata spec.
        """
        meta: Dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "model": model,
            "model_path": model_path,
            "model_type": model_type,
            "seed": seed,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "scheduler": scheduler,
            "sampler": sampler,
            "width": width,
            "height": height,
            "loras": loras or [],
            "vram_profile": vram_profile,
            "mode": mode,
            "created_at": datetime.now().isoformat(),
        }

        if mode == "image_to_image":
            if reference_path:
                meta["reference_image"] = reference_path
            if reference_hash:
                meta["reference_image_hash"] = reference_hash
            if strength is not None:
                meta["strength"] = strength
            if resize_mode:
                meta["resize_mode"] = resize_mode

        return meta

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_png_info(metadata: Dict[str, Any]) -> PngInfo:
        """Convert a metadata dict into a Pillow ``PngInfo`` object.

        Only string, int, float, and bool values are embedded as tEXt
        chunks.  Complex values (lists, dicts) are skipped — they are
        stored in the JSON sidecar only.
        """
        png_info = PngInfo()
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                png_info.add_text(str(key), str(value))
        return png_info

    @staticmethod
    def _json_path(png_path: str) -> str:
        """Derive the JSON sidecar path from a PNG path."""
        return str(Path(png_path).with_suffix(".json"))

    @staticmethod
    def _write_json(metadata: Dict[str, Any], path: str) -> None:
        """Serialise ``metadata`` as pretty-printed JSON."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)
