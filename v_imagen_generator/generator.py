"""DiffusionGenerator — async event-driven image generation loop.

Emits a stream of typed dataclass events via ``async for``:

    queued → loading_model → model_loaded → loading_lora →
    warming_up → generating → progress(N%) → saving →
    completed | error | cancelled

The actual Diffusers pipeline call runs on a thread executor so that the
async generator can yield progress events in real time.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import queue as std_queue
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Union

import torch
from PIL import Image, ImageOps

from v_imagen_generator.model_manager import ModelManager
from v_imagen_generator.output import OutputManager
from v_imagen_generator.request import CancellationToken, GenerateRequest
from v_imagen_generator.result import (
    CancelledEvent,
    CompletedEvent,
    ErrorEvent,
    GenerateResult,
    ImageArtifact,
    ProgressEvent,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ImageInputResolver — carga, valida y prepara imágenes de entrada
# ---------------------------------------------------------------------------


class ImageInputResolver:
    """Resuelve una imagen desde str, Path, o PIL.Image.

    Aplica EXIF transpose, convierte a RGB, redimensiona según resize_mode.
    """

    @staticmethod
    def resolve(
        image_input: Union[str, Path, Image.Image],
        target_width: int,
        target_height: int,
        resize_mode: str = "fit",
    ) -> Image.Image:
        """Cargar y preparar una imagen para img2img."""
        image = ImageInputResolver._load(image_input)

        # EXIF transpose (corrige rotación de fotos de celular)
        try:
            image = ImageOps.exif_transpose(image) or image
        except Exception:
            pass

        # Convertir a RGB (elimina canal alpha)
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Redimensionar
        image = ImageInputResolver._resize(image, target_width, target_height, resize_mode)

        return image

    @staticmethod
    def compute_hash(image: Image.Image) -> str:
        """SHA256 de los bytes de la imagen (útil para metadata)."""
        img_bytes = image.tobytes()
        return hashlib.sha256(img_bytes).hexdigest()[:16]

    @staticmethod
    def _load(image_input: Union[str, Path, Image.Image]) -> Image.Image:
        if isinstance(image_input, Image.Image):
            return image_input
        path = Path(image_input)
        if not path.exists():
            raise FileNotFoundError(f"Reference image not found: {path}")
        return Image.open(str(path))

    @staticmethod
    def _resize(image: Image.Image, target_w: int, target_h: int, mode: str) -> Image.Image:
        w, h = image.size

        if mode == "stretch":
            return image.resize((target_w, target_h), Image.LANCZOS)

        if mode == "crop":
            # Mantener proporción, recortar centro
            ratio = max(target_w / w, target_h / h)
            new_w = int(w * ratio)
            new_h = int(h * ratio)
            image = image.resize((new_w, new_h), Image.LANCZOS)
            left = (new_w - target_w) // 2
            top = (new_h - target_h) // 2
            return image.crop((left, top, left + target_w, top + target_h))

        if mode == "fit":
            # Mantener proporción, rellenar con negro
            ratio = min(target_w / w, target_h / h)
            new_w = int(w * ratio)
            new_h = int(h * ratio)
            image = image.resize((new_w, new_h), Image.LANCZOS)
            canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
            x = (target_w - new_w) // 2
            y = (target_h - new_h) // 2
            canvas.paste(image, (x, y))
            return canvas

        # "none": solo asegurar múltiplo de 8
        w = w - (w % 8)
        h = h - (h % 8)
        return image.resize((max(64, w), max(64, h)), Image.LANCZOS)


# ---------------------------------------------------------------------------
# Simple lifecycle event (used for queued, loading_model, etc.)
# ---------------------------------------------------------------------------


@dataclass
class LifecycleEvent:
    """A simple lifecycle event with a type label and optional message.

    Consumers inspect ``event.type`` to discriminate::

        if event.type == "queued":
            ...
    """

    type: str
    message: str = ""


# ---------------------------------------------------------------------------
# Custom exception for cooperative cancellation
# ---------------------------------------------------------------------------


class GenerationCancelledError(Exception):
    """Raised inside the pipeline thread when CancellationToken fires."""


# ---------------------------------------------------------------------------
# DiffusionGenerator
# ---------------------------------------------------------------------------


class DiffusionGenerator:
    """Core generation loop.  Wires ModelManager + OutputManager together.

    Usage::

        gen = DiffusionGenerator(settings, model_manager, output_manager)
        async for event in gen.generate(request):
            print(event)
    """

    def __init__(
        self,
        settings: Any,
        model_manager: ModelManager,
        output_manager: OutputManager,
    ) -> None:
        self.settings = settings
        self.model_manager = model_manager
        self.output_manager = output_manager

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def generate(
        self, request: GenerateRequest
    ) -> AsyncIterator[object]:
        """Async generator that yields lifecycle events.

        Yields:
            LifecycleEvent, ProgressEvent, CompletedEvent, ErrorEvent,
            or CancelledEvent.
        """
        token = request.cancellation_token
        start_time = 0.0

        # Suppress noisy diffusers deprecations (upcast_vae, etc.)
        warnings.filterwarnings(
            "ignore",
            message=".*upcast_vae.*",
            category=FutureWarning,
        )

        # ---- queued -------------------------------------------------
        yield LifecycleEvent("queued", "Generation queued")

        try:
            # ---- loading_model --------------------------------------
            yield LifecycleEvent("loading_model", "Loading model…")
            if self._is_cancelled(token):
                yield CancelledEvent(message="Cancelled before model load")
                return

            pipeline = await asyncio.get_event_loop().run_in_executor(
                None,
                self.model_manager.get_pipeline,
                request,
                self.settings,
            )

            yield LifecycleEvent("model_loaded", "Model loaded")

            # ---- loading_lora (only if LoRAs are present) ----------
            if request.loras:
                yield LifecycleEvent(
                    "loading_lora", "Applying LoRA adapters…"
                )
                # The LoRAs were already applied inside
                # model_manager.get_pipeline — this event is informational.

            # ---- warming_up -----------------------------------------
            yield LifecycleEvent("warming_up", "Preparing generation…")
            if self._is_cancelled(token):
                yield CancelledEvent(message="Cancelled before generation")
                return

            # ---- Resolve final generation parameters ---------------
            is_flux = self.model_manager.current_model_type == "flux"
            seed = self._resolve_seed(request.seed)
            is_img2img = request.reference_image is not None
            prompt_text = request.prompt
            negative_text = request.negative_prompt

            # ---- Prompt length check (CLIP 77-token limit) ---------
            try:
                tokenizer = pipeline.tokenizer
                tokens = tokenizer(prompt_text, truncation=False)["input_ids"]
                actual = len(tokens)
                max_allowed = getattr(tokenizer, "model_max_length", 77)
                if actual > max_allowed:
                    truncated_tokens = tokens[:max_allowed]
                    prompt_text = tokenizer.decode(
                        truncated_tokens, skip_special_tokens=True
                    ).strip()
                    logger.warning(
                        "Prompt truncado: %d tokens → %d tokens para respetar el límite de CLIP.",
                        actual,
                        max_allowed,
                    )
                if negative_text:
                    negative_tokens = tokenizer(negative_text, truncation=False)["input_ids"]
                    negative_actual = len(negative_tokens)
                    if negative_actual > max_allowed:
                        truncated_negative_tokens = negative_tokens[:max_allowed]
                        negative_text = tokenizer.decode(
                            truncated_negative_tokens, skip_special_tokens=True
                        ).strip()
                        logger.warning(
                            "Prompt negativo truncado: %d tokens → %d tokens para respetar el límite de CLIP.",
                            negative_actual,
                            max_allowed,
                        )
            except Exception:
                pass  # si falla la detección, no bloquear la generación

            # ---- Reference image (img2img) -------------------------
            reference_pil: Optional[Image.Image] = None
            reference_hash: Optional[str] = None
            if is_img2img:
                yield LifecycleEvent("loading_reference", "Loading reference image…")
                try:
                    reference_pil = ImageInputResolver.resolve(
                        request.reference_image,
                        request.width,
                        request.height,
                        request.resize_mode,
                    )
                    reference_hash = ImageInputResolver.compute_hash(reference_pil)
                    yield LifecycleEvent("reference_ready", "Reference image ready")
                except FileNotFoundError as e:
                    yield ErrorEvent(message=str(e))
                    return
                except Exception as e:
                    yield ErrorEvent(
                        message=f"Failed to process reference image: {e}"
                    )
                    return

            # Build pipeline kwargs
            # clip_skip opcional: stop_at_clip_layer tiene prioridad (ComfyUI-style)
            effective_clip_skip = 0
            if request.stop_at_clip_layer != 0:
                effective_clip_skip = max(1, -request.stop_at_clip_layer)
            elif request.clip_skip > 0:
                effective_clip_skip = request.clip_skip

            call_kwargs: Dict[str, Any] = {
                "prompt": prompt_text,
                "num_inference_steps": request.steps,
                "guidance_scale": request.cfg_scale,
                "num_images_per_prompt": 1 if is_img2img else request.batch_size,
            }
            if effective_clip_skip > 0:
                call_kwargs["clip_skip"] = effective_clip_skip

            if is_img2img:
                call_kwargs["image"] = reference_pil
                call_kwargs["strength"] = request.strength
                # Ancho/alto los define la imagen de referencia en img2img
            else:
                call_kwargs["width"] = request.width
                call_kwargs["height"] = request.height

            if not is_flux:
                call_kwargs["negative_prompt"] = negative_text

            # Seed
            if seed is not None and seed >= 0:
                torch_gen = torch.Generator(device="cpu")
                torch_gen.manual_seed(seed)
                call_kwargs["generator"] = torch_gen
            else:
                seed = 0  # placeholder — will be overwritten by result

            # Progress queue (thread-safe, standard queue — no asyncio)
            progress_queue: "std_queue.Queue[ProgressEvent]" = std_queue.Queue()
            cancelled_flag: List[bool] = [False]
            done_event = threading.Event()

            def step_callback(pipe, step_index, timestep, cb_kwargs):
                """Called by Diffusers after every inference step."""
                try:
                    if self._is_cancelled(token):
                        cancelled_flag[0] = True
                        raise GenerationCancelledError()

                    percent = ((step_index + 1) / request.steps) * 100.0
                    ev = ProgressEvent(
                        step=step_index,
                        total_steps=request.steps,
                        percent=min(percent, 100.0),
                        message=f"Step {step_index + 1}/{request.steps}",
                    )
                    progress_queue.put_nowait(ev)
                except GenerationCancelledError:
                    raise
                except Exception:
                    pass  # never crash inside the callback
                return cb_kwargs

            # ---- generating -----------------------------------------
            yield LifecycleEvent("generating", "Generating…")

            start_time = time.time()

            # Run pipeline in a thread so we can yield progress events
            pipe_result: List[Any] = []
            pipe_error: List[Exception] = []

            def run_inference():
                try:
                    out = pipeline(
                        **call_kwargs, callback_on_step_end=step_callback
                    )
                    pipe_result.append(out)
                except GenerationCancelledError:
                    cancelled_flag[0] = True
                except Exception as exc:
                    pipe_error.append(exc)
                finally:
                    done_event.set()

            # Start inference in a thread
            thread = threading.Thread(target=run_inference, daemon=True)
            thread.start()

            # Poll progress queue until inference finishes
            while thread.is_alive() or not progress_queue.empty():
                try:
                    ev = progress_queue.get(timeout=0.1)
                    yield ev
                except std_queue.Empty:
                    continue

            # Wait for thread to finish
            thread.join(timeout=30)

            # Check for errors
            if pipe_error:
                raise pipe_error[0]

            elapsed = time.time() - start_time

            # ---- cancelled? -----------------------------------------
            if cancelled_flag[0]:
                yield CancelledEvent(
                    message="Generation cancelled by user"
                )
                return

            # Check for errors in pipe_result
            if not pipe_result:
                yield ErrorEvent(message="Pipeline returned no result")
                return

            result = pipe_result[0]
            if isinstance(result, Exception):
                raise result

            # ---- saving ---------------------------------------------
            yield LifecycleEvent("saving", "Saving images…")

            images = self._save_results(
                result=result,
                request=request,
                seed=seed,
                elapsed=elapsed,
                reference_path=str(request.reference_image) if isinstance(request.reference_image, (str, Path)) else None,
                reference_hash=reference_hash,
            )

            # ---- completed ------------------------------------------
            yield CompletedEvent(
                result=GenerateResult(
                    images=images,
                    request=request,
                    model_info=self.model_manager.get_current_info(),
                    elapsed_seconds=elapsed,
                )
            )

        except GenerationCancelledError:
            yield CancelledEvent(message="Generation cancelled")
        except TypeError as exc:
            if "added_cond_kwargs" in str(exc) or "NoneType" in str(exc):
                yield ErrorEvent(
                    message=(
                        f"Error de tipo de modelo — el checkpoint se cargó con el pipeline "
                        f"incorrecto.\n"
                        f"  Detectado como: {self.model_manager.current_model_type}\n"
                        f"  Sugerencia: especificá manualmente el tipo con "
                        f"model_type='sd15' o model_type='sdxl'."
                    ),
                    exception=exc,
                )
            else:
                logger.exception("Generation failed")
                yield ErrorEvent(message=str(exc), exception=exc)
        except Exception as exc:
            logger.exception("Generation failed")
            yield ErrorEvent(message=str(exc), exception=exc)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_cancelled(token: Optional[CancellationToken]) -> bool:
        """Check whether the cancellation token has been triggered."""
        return token is not None and token.cancelled

    @staticmethod
    def _resolve_seed(seed: Optional[int]) -> int:
        """Return a valid seed.

        If *seed* is ``None`` or ``-1``, a random seed is generated.
        """
        if seed is None or seed < 0:
            return int(torch.randint(0, 2**31 - 1, (1,)).item())
        return seed

    def _save_results(
        self,
        result: Any,
        request: GenerateRequest,
        seed: int,
        elapsed: float,
        reference_path: Optional[str] = None,
        reference_hash: Optional[str] = None,
    ) -> List[ImageArtifact]:
        """Convert pipeline output to saved images and return artifacts.

        Handles both single-image and batched results.
        """
        artifacts: List[ImageArtifact] = []

        # Determine output directory (request override > settings)
        output_dir = (
            request.output_dir
            or self.settings.output_directory
            or os.getcwd()
        )

        # Model info for metadata
        model_info = self.model_manager.get_current_info()
        model_path = (
            self.model_manager.current_key.model_path
            if self.model_manager.current_key
            else ""
        )
        model_type = self.model_manager.current_model_type or ""

        # Resolved model name from request
        model_name = (
            request.model
            or (hasattr(self.settings, "default_model") and self.settings.default_model)
            or ""
        )

        num_images = len(result.images) if hasattr(result, "images") else 1
        pil_images: List[Image.Image] = []

        if hasattr(result, "images"):
            pil_images = result.images
        elif isinstance(result, Image.Image):
            pil_images = [result]
        else:
            # Some pipelines return a tuple/list — grab the first element
            if isinstance(result, (list, tuple)) and len(result) > 0:
                pil_images = [result[0]] if not isinstance(result[0], Image.Image) else list(result)  # type: ignore[arg-type]
            else:
                logger.warning("Unexpected pipeline result type: %s", type(result))
                return artifacts

        # Use a single OutputManager for the whole batch (counter increments)
        om = OutputManager(
            output_dir=output_dir,
            auto_create=getattr(self.settings, "auto_create_output_dir", True),
        )

        for idx, pil_img in enumerate(pil_images):
            actual_seed = seed + idx if seed != 0 else seed

            metadata = self.output_manager.build_metadata(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                model=model_name,
                model_path=model_path,
                model_type=model_type,
                seed=actual_seed,
                steps=request.steps,
                cfg_scale=request.cfg_scale,
                scheduler=request.scheduler,
                sampler=request.sampler,
                width=pil_img.width,
                height=pil_img.height,
                loras=[
                    {"path": l.path, "weight": l.weight}
                    for l in (request.loras or [])
                ],
                vram_profile=request.vram_profile,
                mode="image_to_image" if reference_path else "text_to_image",
                reference_path=reference_path,
                reference_hash=reference_hash,
                strength=request.strength if reference_path else None,
                resize_mode=request.resize_mode if reference_path else None,
            )

            # Use a single OutputManager for the whole batch (counter increments)
            png_path = om.save_image(
                pil_img,
                filename_prefix=request.filename_prefix,
                metadata=metadata,
                save_metadata_flag=request.save_metadata,
            )

            artifacts.append(
                ImageArtifact(
                    path=png_path,
                    seed=actual_seed,
                    width=pil_img.width,
                    height=pil_img.height,
                    metadata=metadata,
                )
            )

        return artifacts
