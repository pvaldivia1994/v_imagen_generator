from __future__ import annotations

import hashlib
import logging
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import torch
from PIL import Image, ImageOps

from v_imagen_generator.model_manager import ModelManager
from v_imagen_generator.output import OutputManager
from v_imagen_generator.request import GenerateRequest
from v_imagen_generator.result import GenerateResult, ImageArtifact

logger = logging.getLogger(__name__)

warnings.filterwarnings(
    "ignore",
    message="Token indices sequence length is longer than the specified maximum sequence length for this model.*",
    category=UserWarning,
)


class ImageInputResolver:
    @staticmethod
    def resolve(
        image_input: Union[str, Path, Image.Image],
        target_width: int,
        target_height: int,
        resize_mode: str = "fit",
    ) -> Image.Image:
        image = ImageInputResolver._load(image_input)

        try:
            image = ImageOps.exif_transpose(image) or image
        except Exception:
            pass

        if image.mode != "RGB":
            image = image.convert("RGB")

        image = ImageInputResolver._resize(image, target_width, target_height, resize_mode)

        return image

    @staticmethod
    def compute_hash(image: Image.Image) -> str:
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
            ratio = max(target_w / w, target_h / h)
            new_w = int(w * ratio)
            new_h = int(h * ratio)
            image = image.resize((new_w, new_h), Image.LANCZOS)
            left = (new_w - target_w) // 2
            top = (new_h - target_h) // 2
            return image.crop((left, top, left + target_w, top + target_h))

        if mode == "fit":
            ratio = min(target_w / w, target_h / h)
            new_w = int(w * ratio)
            new_h = int(h * ratio)
            image = image.resize((new_w, new_h), Image.LANCZOS)
            canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
            x = (target_w - new_w) // 2
            y = (target_h - new_h) // 2
            canvas.paste(image, (x, y))
            return canvas

        w = w - (w % 8)
        h = h - (h % 8)
        return image.resize((max(64, w), max(64, h)), Image.LANCZOS)


@dataclass
class PromptEncodingResult:
    prompt_embeds: Optional[torch.Tensor] = None
    negative_prompt_embeds: Optional[torch.Tensor] = None
    pooled_prompt_embeds: Optional[torch.Tensor] = None
    negative_pooled_prompt_embeds: Optional[torch.Tensor] = None
    prompt_token_count: int = 0
    negative_prompt_token_count: int = 0
    prompt_chunk_count: int = 1
    negative_prompt_chunk_count: int = 1


class DiffusionGenerator:
    def __init__(
        self,
        settings: Any,
        model_manager: ModelManager,
        output_manager: OutputManager,
    ) -> None:
        self.settings = settings
        self.model_manager = model_manager
        self.output_manager = output_manager

    def generate(
        self,
        request: GenerateRequest,
        on_progress: Optional[Callable[[int, int, float, str], None]] = None,
    ) -> GenerateResult:
        warnings.filterwarnings(
            "ignore",
            message=".*upcast_vae.*",
            category=FutureWarning,
        )

        pipeline = self.model_manager.get_pipeline(request, self.settings)

        is_flux = self.model_manager.current_model_type == "flux"
        is_sdxl = self.model_manager.current_model_type == "sdxl"
        seed = self._resolve_seed(request.seed)
        is_img2img = request.reference_image is not None

        prompt_token_count = None
        negative_token_count = None
        prompt_chunk_count = 1
        negative_chunk_count = 1
        prompt_was_chunked = False
        negative_was_chunked = False

        reference_pil: Optional[Image.Image] = None
        reference_hash: Optional[str] = None
        if is_img2img:
            try:
                reference_pil = ImageInputResolver.resolve(
                    request.reference_image,
                    request.width,
                    request.height,
                    request.resize_mode,
                )
                reference_hash = ImageInputResolver.compute_hash(reference_pil)
            except FileNotFoundError as e:
                raise RuntimeError(str(e))
            except Exception as e:
                raise RuntimeError(f"Failed to process reference image: {e}")

        effective_clip_skip = 0
        if request.stop_at_clip_layer != 0:
            effective_clip_skip = max(1, -request.stop_at_clip_layer)
        elif request.clip_skip > 0:
            effective_clip_skip = request.clip_skip

        prompt_encoding: Optional[PromptEncodingResult] = None
        should_use_prompt_embeddings = not is_flux and hasattr(
            pipeline, "encode_prompt"
        )
        if should_use_prompt_embeddings:
            try:
                if is_sdxl:
                    self._move_component_to_device(
                        getattr(pipeline, "text_encoder", None),
                        "cuda",
                        "text_encoder",
                    )
                    self._move_component_to_device(
                        getattr(pipeline, "text_encoder_2", None),
                        "cuda",
                        "text_encoder_2",
                    )
                logger.info(
                    "Encoding prompts via chunked embeddings | sdxl=%s | prompt_tokens=%s | negative_tokens=%s | clip_skip=%s",
                    is_sdxl,
                    len(request.prompt or ""),
                    len(request.negative_prompt or ""),
                    effective_clip_skip if effective_clip_skip > 0 else None,
                )
                prompt_encoding = self._encode_prompt_embeddings(
                    pipeline=pipeline,
                    prompt=request.prompt,
                    negative_prompt=request.negative_prompt,
                    is_sdxl=is_sdxl,
                    clip_skip=effective_clip_skip if effective_clip_skip > 0 else None,
                    do_classifier_free_guidance=request.cfg_scale > 1.0
                    or bool(request.negative_prompt),
                )
                prompt_token_count = prompt_encoding.prompt_token_count
                negative_token_count = prompt_encoding.negative_prompt_token_count
                prompt_chunk_count = prompt_encoding.prompt_chunk_count
                negative_chunk_count = prompt_encoding.negative_prompt_chunk_count
                prompt_was_chunked = prompt_chunk_count > 1
                negative_was_chunked = negative_chunk_count > 1
                logger.info(
                    "Chunked embeddings ready | prompt_shape=%s | negative_shape=%s",
                    tuple(prompt_encoding.prompt_embeds.shape) if prompt_encoding.prompt_embeds is not None else None,
                    tuple(prompt_encoding.negative_prompt_embeds.shape) if prompt_encoding.negative_prompt_embeds is not None else None,
                )
            except Exception:
                logger.exception(
                    "Prompt embedding failed, falling back to raw prompt strings"
                )
                prompt_encoding = None

        call_kwargs: Dict[str, Any] = {
            "num_inference_steps": request.steps,
            "guidance_scale": request.cfg_scale,
            "num_images_per_prompt": 1 if is_img2img else request.batch_size,
        }

        if prompt_encoding is not None and prompt_encoding.prompt_embeds is not None:
            call_kwargs["prompt_embeds"] = prompt_encoding.prompt_embeds
            if prompt_encoding.negative_prompt_embeds is not None:
                call_kwargs["negative_prompt_embeds"] = (
                    prompt_encoding.negative_prompt_embeds
                )
            if is_sdxl and prompt_encoding.pooled_prompt_embeds is not None:
                call_kwargs["pooled_prompt_embeds"] = (
                    prompt_encoding.pooled_prompt_embeds
                )
            if is_sdxl and prompt_encoding.negative_pooled_prompt_embeds is not None:
                call_kwargs["negative_pooled_prompt_embeds"] = (
                    prompt_encoding.negative_pooled_prompt_embeds
                )
        else:
            call_kwargs["prompt"] = request.prompt
            if not is_flux:
                call_kwargs["negative_prompt"] = request.negative_prompt
            if is_sdxl:
                call_kwargs["prompt_2"] = request.prompt
                if request.negative_prompt is not None:
                    call_kwargs["negative_prompt_2"] = request.negative_prompt
            if effective_clip_skip > 0:
                call_kwargs["clip_skip"] = effective_clip_skip

        if is_img2img:
            call_kwargs["image"] = reference_pil
            call_kwargs["strength"] = request.strength
        else:
            call_kwargs["width"] = request.width
            call_kwargs["height"] = request.height

        if is_sdxl:
            call_kwargs["original_size"] = (request.width, request.height)
            call_kwargs["target_size"] = (request.width, request.height)
            call_kwargs["negative_original_size"] = (request.width, request.height)
            call_kwargs["negative_target_size"] = (request.width, request.height)

        # Seed
        if seed is not None and seed >= 0:
            torch_gen = torch.Generator(device="cuda")
            torch_gen.manual_seed(seed)
            call_kwargs["generator"] = torch_gen
        else:
            seed = 0

        if on_progress:
            def step_callback(pipe, step_index, timestep, cb_kwargs):
                percent = ((step_index + 1) / request.steps) * 100.0
                on_progress(
                    step_index,
                    request.steps,
                    min(percent, 100.0),
                    f"Step {step_index + 1}/{request.steps}",
                )
                return cb_kwargs
        else:
            step_callback = None

        logger.info(
            "Inference start | steps=%s | cfg=%s | sampler=%s | scheduler=%s | size=%sx%s | batch=%s | sdxl=%s | fast_mode=%s",
            request.steps,
            request.cfg_scale,
            request.sampler,
            request.scheduler,
            request.width,
            request.height,
            request.batch_size,
            is_sdxl,
            request.vram_profile == "fast",
        )

        start_time = time.time()
        try:
            out = pipeline(
                **call_kwargs,
                callback_on_step_end=step_callback,
                callback_on_step_end_tensor_inputs=["latents"] if step_callback else None,
            )
        except Exception as exc:
            logger.exception("Generation failed")
            raise RuntimeError(str(exc)) from exc

        elapsed = time.time() - start_time
        logger.info("Inference finished in %.2fs", elapsed)

        images = self._save_results(
            result=out,
            request=request,
            seed=seed,
            elapsed=elapsed,
            reference_path=str(request.reference_image) if isinstance(request.reference_image, (str, Path)) else None,
            reference_hash=reference_hash,
            prompt_token_count=prompt_token_count,
            negative_token_count=negative_token_count,
            prompt_chunk_count=prompt_chunk_count,
            negative_prompt_chunk_count=negative_chunk_count,
            prompt_was_chunked=prompt_was_chunked,
            negative_was_chunked=negative_was_chunked,
        )

        return GenerateResult(
            images=images,
            request=request,
            model_info=self.model_manager.get_current_info(),
            elapsed_seconds=elapsed,
        )

    @staticmethod
    def _resolve_seed(seed: Optional[int]) -> int:
        if seed is None or seed < 0:
            return int(torch.randint(0, 2**31 - 1, (1,)).item())
        return seed

    @staticmethod
    def _get_pipeline_device(pipeline: Any) -> torch.device:
        device = getattr(pipeline, "_execution_device", None)
        if device is not None:
            return torch.device(device)
        if hasattr(pipeline, "device"):
            return torch.device(getattr(pipeline, "device"))
        return torch.device("cpu")

    @staticmethod
    def _move_component_to_device(component: Any, device: str, label: str) -> None:
        try:
            if component is None:
                return
            mover = getattr(component, "to", None)
            if callable(mover):
                mover(device)
                logger.info("CUDA: %s moved to %s", label, device)
        except Exception as exc:
            logger.info("CUDA: %s could not move to %s (%s)", label, device, exc)

    @staticmethod
    def _tokenizer_special_tokens(tokenizer: Any) -> int:
        try:
            return int(tokenizer.num_special_tokens_to_add(pair=False))
        except Exception:
            return 2

    @staticmethod
    def _tokenizer_content_limit(tokenizer: Any) -> int:
        max_allowed = int(getattr(tokenizer, "model_max_length", 77) or 77)
        special_tokens = DiffusionGenerator._tokenizer_special_tokens(tokenizer)
        safety_margin = 6
        return max(1, max_allowed - special_tokens - safety_margin)

    @staticmethod
    def _tokenize_prompt_text(tokenizer: Any, text: str) -> List[int]:
        if not text:
            return []
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None:
            try:
                return list(backend.encode(text).ids)
            except Exception:
                pass

        tokens = tokenizer.tokenize(text)
        if not tokens:
            return []
        return list(tokenizer.convert_tokens_to_ids(tokens))

    @staticmethod
    def _chunk_token_ids(token_ids: List[int], chunk_size: int) -> List[List[int]]:
        if not token_ids:
            return [[]]
        return [token_ids[i : i + chunk_size] for i in range(0, len(token_ids), chunk_size)]

    @staticmethod
    def _decode_token_chunk(tokenizer: Any, token_ids: List[int]) -> str:
        if not token_ids:
            return ""
        return tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    @staticmethod
    def _build_token_chunk_tensor(tokenizer: Any, token_ids: List[int], device: torch.device) -> torch.Tensor:
        max_length = int(getattr(tokenizer, "model_max_length", 77) or 77)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0

        input_ids = list(token_ids)
        input_ids = tokenizer.build_inputs_with_special_tokens(input_ids)
        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
        if len(input_ids) < max_length:
            input_ids.extend([pad_id] * (max_length - len(input_ids)))
        return torch.tensor([input_ids], device=device, dtype=torch.long)

    @staticmethod
    def _pad_conditioning_tensor(tensor: torch.Tensor, target_len: int) -> torch.Tensor:
        if tensor.shape[1] >= target_len:
            return tensor
        pad_len = target_len - tensor.shape[1]
        pad_token = tensor[:, -1:, :].repeat(1, pad_len, 1)
        return torch.cat([tensor, pad_token], dim=1)

    @staticmethod
    def _average_pool_embeddings(
        embeddings: List[torch.Tensor], weights: List[int]
    ) -> torch.Tensor:
        stacked = torch.stack(embeddings, dim=0)
        weight_tensor = torch.tensor(weights, device=stacked.device, dtype=stacked.dtype)
        weight_tensor = weight_tensor / weight_tensor.sum().clamp(min=1)
        return (stacked * weight_tensor.view(-1, 1, 1)).sum(dim=0)

    @staticmethod
    def _extract_pooled_text_embeds(outputs: Any) -> Optional[torch.Tensor]:
        if outputs is None:
            return None

        for attr_name in ("text_embeds", "pooler_output", "pooled_output"):
            pooled = getattr(outputs, attr_name, None)
            if pooled is not None:
                return pooled

        if isinstance(outputs, (list, tuple)):
            for candidate in outputs[1:]:
                if isinstance(candidate, torch.Tensor) and candidate.ndim == 2:
                    return candidate

        return None

    def _encode_prompt_embeddings(
        self,
        pipeline: Any,
        prompt: str,
        negative_prompt: Optional[str],
        is_sdxl: bool,
        clip_skip: Optional[int] = None,
        do_classifier_free_guidance: bool = True,
    ) -> PromptEncodingResult:
        tokenizer = getattr(pipeline, "tokenizer", None)
        if tokenizer is None:
            raise AttributeError("Pipeline does not expose a tokenizer")

        tokenizer_2 = getattr(pipeline, "tokenizer_2", None) if is_sdxl else None
        text_encoder = getattr(pipeline, "text_encoder", None)
        text_encoder_2 = getattr(pipeline, "text_encoder_2", None) if is_sdxl else None
        device = self._get_pipeline_device(pipeline)
        chunk_size = self._tokenizer_content_limit(tokenizer)
        chunk_size_2 = self._tokenizer_content_limit(tokenizer_2) if tokenizer_2 is not None else chunk_size

        prompt_ids = self._tokenize_prompt_text(tokenizer, prompt)
        prompt_chunks = self._chunk_token_ids(prompt_ids, chunk_size)
        prompt_chunk_weights = [max(1, len(chunk)) for chunk in prompt_chunks] or [1]

        prompt_ids_2 = prompt_ids
        prompt_chunks_2 = prompt_chunks
        prompt_chunk_weights_2 = prompt_chunk_weights
        if tokenizer_2 is not None:
            prompt_ids_2 = self._tokenize_prompt_text(tokenizer_2, prompt)
            prompt_chunks_2 = self._chunk_token_ids(prompt_ids_2, chunk_size_2)
            prompt_chunk_weights_2 = [max(1, len(chunk)) for chunk in prompt_chunks_2] or [1]

        negative_ids = []
        negative_chunks: List[List[int]] = []
        negative_chunk_weights: List[int] = []
        negative_ids_2 = []
        negative_chunks_2: List[List[int]] = []
        negative_chunk_weights_2: List[int] = []
        if do_classifier_free_guidance:
            negative_source = negative_prompt or ""
            negative_ids = self._tokenize_prompt_text(tokenizer, negative_source)
            negative_chunks = self._chunk_token_ids(negative_ids, chunk_size)
            negative_chunk_weights = [max(1, len(chunk)) for chunk in negative_chunks] or [1]
            if tokenizer_2 is not None:
                negative_ids_2 = self._tokenize_prompt_text(tokenizer_2, negative_source)
                negative_chunks_2 = self._chunk_token_ids(negative_ids_2, chunk_size_2)
                negative_chunk_weights_2 = [max(1, len(chunk)) for chunk in negative_chunks_2] or [1]

        prompt_embeds_chunks: List[torch.Tensor] = []
        negative_embeds_chunks: List[torch.Tensor] = []
        pooled_prompt_embeds_chunks: List[torch.Tensor] = []
        negative_pooled_prompt_embeds_chunks: List[torch.Tensor] = []
        pooled_prompt_weights: List[int] = []
        negative_pooled_weights: List[int] = []

        chunk_count = max(
            len(prompt_chunks),
            len(prompt_chunks_2),
            len(negative_chunks) if negative_chunks else 1,
            len(negative_chunks_2) if negative_chunks_2 else 1,
        )
        prompt_chunks.extend([[]] * (chunk_count - len(prompt_chunks)))
        prompt_chunk_weights.extend([1] * (chunk_count - len(prompt_chunk_weights)))
        if tokenizer_2 is not None:
            prompt_chunks_2.extend([[]] * (chunk_count - len(prompt_chunks_2)))
            prompt_chunk_weights_2.extend([1] * (chunk_count - len(prompt_chunk_weights_2)))
        if negative_chunks:
            negative_chunks.extend([[]] * (chunk_count - len(negative_chunks)))
            negative_chunk_weights.extend([1] * (chunk_count - len(negative_chunk_weights)))
        if negative_chunks_2:
            negative_chunks_2.extend([[]] * (chunk_count - len(negative_chunks_2)))
            negative_chunk_weights_2.extend([1] * (chunk_count - len(negative_chunk_weights_2)))

        for index in range(chunk_count):
            prompt_input_ids = self._build_token_chunk_tensor(tokenizer, prompt_chunks[index], device)
            prompt_outputs = text_encoder(prompt_input_ids, output_hidden_states=True)
            if clip_skip is None:
                prompt_embeds = prompt_outputs.hidden_states[-2]
            else:
                prompt_embeds = prompt_outputs.hidden_states[-(clip_skip + 2)]
            prompt_embeds_chunks.append(prompt_embeds)

            if is_sdxl and tokenizer_2 is not None and text_encoder_2 is not None:
                prompt_input_ids_2 = self._build_token_chunk_tensor(tokenizer_2, prompt_chunks_2[index], device)
                prompt_outputs_2 = text_encoder_2(prompt_input_ids_2, output_hidden_states=True)
                if clip_skip is None:
                    prompt_embeds_2 = prompt_outputs_2.hidden_states[-2]
                else:
                    prompt_embeds_2 = prompt_outputs_2.hidden_states[-(clip_skip + 2)]
                prompt_embeds_chunks[-1] = torch.cat([prompt_embeds_chunks[-1], prompt_embeds_2], dim=-1)
                pooled_prompt_embeds = self._extract_pooled_text_embeds(prompt_outputs_2)
                if pooled_prompt_embeds is not None:
                    pooled_prompt_embeds_chunks.append(pooled_prompt_embeds)
                    pooled_prompt_weights.append(prompt_chunk_weights_2[index])

            if do_classifier_free_guidance:
                negative_source_ids = negative_chunks[index] if negative_chunks else []
                negative_input_ids = self._build_token_chunk_tensor(tokenizer, negative_source_ids, device)
                negative_outputs = text_encoder(negative_input_ids, output_hidden_states=True)
                negative_prompt_embeds = negative_outputs.hidden_states[-2]
                negative_embeds_chunks.append(negative_prompt_embeds)

                if is_sdxl and tokenizer_2 is not None and text_encoder_2 is not None:
                    negative_source_ids_2 = negative_chunks_2[index] if negative_chunks_2 else []
                    negative_input_ids_2 = self._build_token_chunk_tensor(tokenizer_2, negative_source_ids_2, device)
                    negative_outputs_2 = text_encoder_2(negative_input_ids_2, output_hidden_states=True)
                    negative_prompt_embeds_2 = negative_outputs_2.hidden_states[-2]
                    negative_embeds_chunks[-1] = torch.cat([negative_embeds_chunks[-1], negative_prompt_embeds_2], dim=-1)
                    negative_pooled_prompt_embeds = self._extract_pooled_text_embeds(negative_outputs_2)
                    if negative_pooled_prompt_embeds is not None:
                        negative_pooled_prompt_embeds_chunks.append(negative_pooled_prompt_embeds)
                        negative_pooled_weights.append(negative_chunk_weights_2[index] if negative_chunk_weights_2 else 1)

        prompt_embeds = torch.cat(prompt_embeds_chunks, dim=1)
        negative_prompt_embeds = None
        if negative_embeds_chunks:
            negative_prompt_embeds = torch.cat(negative_embeds_chunks, dim=1)
            target_len = max(prompt_embeds.shape[1], negative_prompt_embeds.shape[1])
            prompt_embeds = self._pad_conditioning_tensor(prompt_embeds, target_len)
            negative_prompt_embeds = self._pad_conditioning_tensor(negative_prompt_embeds, target_len)

        pooled_prompt_embeds = None
        negative_pooled_prompt_embeds = None
        if is_sdxl:
            if pooled_prompt_embeds_chunks:
                pooled_prompt_embeds = self._average_pool_embeddings(
                    pooled_prompt_embeds_chunks,
                    pooled_prompt_weights,
                )
            if negative_pooled_prompt_embeds_chunks:
                negative_pooled_prompt_embeds = self._average_pool_embeddings(
                    negative_pooled_prompt_embeds_chunks,
                    negative_pooled_weights or [1] * len(negative_pooled_prompt_embeds_chunks),
                )

        return PromptEncodingResult(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            pooled_prompt_embeds=pooled_prompt_embeds,
            negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
            prompt_token_count=len(prompt_ids),
            negative_prompt_token_count=len(negative_ids) if negative_prompt is not None else 0,
            prompt_chunk_count=len(prompt_chunks),
            negative_prompt_chunk_count=len(negative_chunks) if negative_chunks else 0,
        )

    def _save_results(
        self,
        result: Any,
        request: GenerateRequest,
        seed: int,
        elapsed: float,
        reference_path: Optional[str] = None,
        reference_hash: Optional[str] = None,
        prompt_token_count: Optional[int] = None,
        negative_token_count: Optional[int] = None,
        prompt_chunk_count: Optional[int] = None,
        negative_prompt_chunk_count: Optional[int] = None,
        prompt_was_chunked: bool = False,
        negative_was_chunked: bool = False,
    ) -> List[ImageArtifact]:
        artifacts: List[ImageArtifact] = []

        output_dir = (
            request.output_dir
            or self.settings.output_directory
            or os.getcwd()
        )

        model_info = self.model_manager.get_current_info()

        pil_images: List[Image.Image] = []

        if hasattr(result, "images"):
            pil_images = result.images
        elif isinstance(result, Image.Image):
            pil_images = [result]
        else:
            if isinstance(result, (list, tuple)) and len(result) > 0:
                pil_images = [result[0]] if not isinstance(result[0], Image.Image) else list(result)
            else:
                logger.warning("Unexpected pipeline result type: %s", type(result))
                return artifacts

        om = OutputManager(
            output_dir=output_dir,
            auto_create=getattr(self.settings, "auto_create_output_dir", True),
        )

        for idx, pil_img in enumerate(pil_images):
            actual_seed = seed + idx if seed != 0 else seed

            metadata = self.output_manager.build_metadata(
                request=request,
                model_info=model_info,
                seed=actual_seed,
                width=pil_img.width,
                height=pil_img.height,
                reference_path=reference_path,
                reference_hash=reference_hash,
                prompt_token_count=prompt_token_count,
                negative_prompt_token_count=negative_token_count,
                prompt_chunk_count=prompt_chunk_count,
                negative_prompt_chunk_count=negative_prompt_chunk_count,
                prompt_was_chunked=prompt_was_chunked,
                negative_was_chunked=negative_was_chunked,
            )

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
