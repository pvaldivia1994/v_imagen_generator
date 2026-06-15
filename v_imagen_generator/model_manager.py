"""ModelManager — singleton pipeline cache with in-place scheduler/LoRA hot-swap.

Manages the lifecycle of Diffusers pipelines.  Scheduler and LoRA changes
happen **in-place** on the loaded pipeline — only model_path / model_type /
precision / vram_profile / tiny_vae trigger a full reload.
"""

from __future__ import annotations

import functools
import gc
import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from diffusers import (
    AutoencoderTiny,
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    DPMSolverSDEScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    HeunDiscreteScheduler,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLPipeline,
    UniPCMultistepScheduler,
)

from v_imagen_generator.config import ConfigLoader
from v_imagen_generator.request import GenerateRequest, GenerationMode, LoraRequest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Scheduler lookup
# ---------------------------------------------------------------------------

SCHEDULER_MAP: Dict[str, type] = {
    "ddim": DDIMScheduler,
    "dpmpp_2m": DPMSolverMultistepScheduler,
    "dpmpp_2m_sde": DPMSolverMultistepScheduler,
    "dpmpp_sde": DPMSolverSDEScheduler,
    "euler": EulerDiscreteScheduler,
    "euler_a": EulerAncestralDiscreteScheduler,
    "heun": HeunDiscreteScheduler,
    "unipc": UniPCMultistepScheduler,
}

# ---------------------------------------------------------------------------
# Pipeline class per model type
# ---------------------------------------------------------------------------

PIPELINE_MAP: Dict[str, type] = {
    "sd15": StableDiffusionPipeline,
    "sdxl": StableDiffusionXLPipeline,
}

# ---------------------------------------------------------------------------
# Tiny VAE repository per model type
# ---------------------------------------------------------------------------

TINY_VAE_MAP: Dict[str, str] = {
    "sd15": "madebyollin/taesd",
    "sdxl": "madebyollin/taesdxl",
    "flux": "madebyollin/taef1",
    "sd3": "madebyollin/taesd3",
}

# ---------------------------------------------------------------------------
# Pipeline cache key
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineKey:
    """Immutable key that identifies a cached pipeline configuration.

    Only fields that *require a full pipeline reload* are included.
    Scheduler and LoRA changes are handled in-place on the existing pipeline.
    """

    model_path: str
    model_type: str
    precision: str
    vram_profile: str
    tiny_vae: bool
    mode: str = "text_to_image"
    vae_path: str = ""


# ---------------------------------------------------------------------------
# ModelManager singleton
# ---------------------------------------------------------------------------


class ModelManager:
    """Singleton that caches one Diffusers pipeline and hot-swaps scheduler/LoRA.

    Usage::

        mm = ModelManager(settings)
        pipe = mm.get_pipeline(request, settings)
        # Scheduler and LoRA on *request* are applied in-place if the
        # pipeline is already loaded; otherwise they are applied during load.
    """

    _instance = None
    _initialized: bool = False

    def __new__(cls, settings=None) -> "ModelManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, settings=None) -> None:
        if self._initialized:
            return
        self._initialized = True
        self.settings = settings
        self.current_key: Optional[PipelineKey] = None
        self.pipeline = None
        self._current_sampler: Optional[str] = None
        self._current_schedule: str = "normal"
        self._current_loras: List[LoraRequest] = []
        self._current_model_type: Optional[str] = None
        self._current_model_family: Optional[str] = None
        self._current_workflow_profile: Optional[str] = None
        self._current_family_supported: bool = True
        self._current_family_reason: Optional[str] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        """Whether a pipeline is currently cached in memory."""
        return self.pipeline is not None

    @property
    def current_model_type(self) -> Optional[str]:
        """Model type of the currently loaded pipeline (e.g. ``"sdxl"``)."""
        return self._current_model_type

    @property
    def current_model_family(self) -> Optional[str]:
        """More specific family label (e.g. ``"illustrious_sdxl"``)."""
        return self._current_model_family

    def get_pipeline(
        self,
        request: GenerateRequest,
        settings: Any,
    ):
        """Return a pipeline for *request*, loading or reusing as needed.

        Full reload happens only when *model_path*, *model_type*,
        *precision*, *vram_profile*, or *tiny_vae* change.
        Scheduler and LoRA differences are handled via in-place hot-swap.
        """
        model_path = self._resolve_model_path(request, settings)
        model_family = self._resolve_model_family(request, model_path, settings)
        model_type = self._resolve_model_type(request, model_path, settings)
        family_spec = ConfigLoader.get_family_spec(model_family)
        if family_spec is not None and not family_spec.supported:
            raise RuntimeError(
                family_spec.unsupported_reason
                or f"Model family {model_family!r} is not supported in this installation."
            )
        precision = settings.torch_dtype
        vram_profile = request.vram_profile
        tiny_vae = getattr(request, "tiny_vae", False)
        vae_path = request.vae_path or ""

        # Auto-detect generation mode
        mode = request.mode or GenerationMode.IMAGE_TO_IMAGE if request.reference_image else GenerationMode.TEXT_TO_IMAGE

        key = PipelineKey(
            model_path=model_path,
            model_type=model_type,
            mode=mode.value,
            precision=precision,
            vram_profile=vram_profile,
            tiny_vae=tiny_vae,
            vae_path=vae_path,
        )

        needs_reload = self.pipeline is None or self.current_key != key

        if needs_reload:
            self._unload()
            self.pipeline = self._load(
                model_path=model_path,
                model_type=model_type,
                mode=mode,
                precision=precision,
                vram_profile=vram_profile,
                tiny_vae=tiny_vae,
                vae_path=vae_path,
                sampler_name=request.sampler,
                schedule=request.scheduler,
                loras=request.loras or [],
                model_family=model_family,
                workflow_profile=request.workflow_profile,
            )
            self.current_key = key
            self._current_model_type = model_type
            self._current_model_family = model_family
            self._current_workflow_profile = request.workflow_profile
            self._current_family_supported = family_spec.supported if family_spec else True
            self._current_family_reason = family_spec.unsupported_reason if family_spec else None
            self._current_sampler = request.sampler
            self._current_schedule = request.scheduler
            self._current_loras = list(request.loras) if request.loras else []
        else:
            # --- In-place hot-swaps ---------------------------------
            needs_reapply = False
            if request.sampler != self._current_sampler or request.scheduler != self._current_schedule:
                self._apply_sampler(self.pipeline, request.sampler, request.scheduler)
                self._current_sampler = request.sampler
                self._current_schedule = request.scheduler

            self._current_model_family = model_family
            self._current_workflow_profile = request.workflow_profile
            self._current_family_supported = family_spec.supported if family_spec else True
            self._current_family_reason = family_spec.unsupported_reason if family_spec else None

            incoming_loras = list(request.loras) if request.loras else []
            if incoming_loras != self._current_loras:
                self._apply_loras(self.pipeline, incoming_loras)
                self._current_loras = incoming_loras

        return self.pipeline

    def unload_current(self) -> None:
        """Unload the current pipeline and release GPU memory."""
        self._unload()

    def get_current_info(self) -> Dict[str, Any]:
        """Return metadata about the currently loaded pipeline."""
        if self.pipeline is None:
            return {"loaded": False}
        return {
            "loaded": True,
            "model_path": self.current_key.model_path if self.current_key else None,
            "model_type": self._current_model_type,
            "model_family": self._current_model_family,
            "workflow_profile": self._current_workflow_profile,
            "family_supported": self._current_family_supported,
            "family_reason": self._current_family_reason,
            "sampler": self._current_sampler,
            "schedule": self._current_schedule,
            "scheduler": self._current_schedule,
            "loras": [{"path": l.path, "weight": l.weight} for l in self._current_loras],
        }

    # ------------------------------------------------------------------
    # Internal: CUDA detection (dual method like v_llama)
    # ------------------------------------------------------------------

    @staticmethod
    @functools.lru_cache(maxsize=1)
    def _detect_cuda() -> dict:
        """Detect CUDA availability via nvidia-smi (OS) and torch (Python).

        Returns a dict::
            {"available": bool, "gpu_name": str, "vram_total_gb": float,
             "torch_cuda": bool, "nvidia_smi": bool}
        """
        info: dict = {
            "available": False,
            "gpu_name": "No GPU detected",
            "vram_total_gb": 0.0,
            "torch_cuda": False,
            "nvidia_smi": False,
        }

        # --- nvidia-smi (OS-level check) --------------------------------
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
                timeout=10,
            )
            lines = result.stdout.strip().split("\n")
            if lines and lines[0]:
                parts = [p.strip() for p in lines[0].split(",")]
                if len(parts) >= 2:
                    info["nvidia_smi"] = True
                    info["gpu_name"] = parts[0]
                    info["vram_total_gb"] = round(float(parts[1]) / 1024, 2)
                    info["available"] = True
        except Exception:
            pass

        # --- torch.cuda.is_available() (Python-level) --------------------
        try:
            if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
                info["torch_cuda"] = True
                info["available"] = True
                if not info["nvidia_smi"]:
                    info["gpu_name"] = torch.cuda.get_device_name(0)
                    try:
                        free, total = torch.cuda.mem_get_info(0)
                        if total:
                            info["vram_total_gb"] = round(total / (1024**3), 2)
                    except Exception:
                        pass
        except Exception:
            pass

        return info

    @staticmethod
    def _check_cuda_or_warn() -> bool:
        cuda = ModelManager._detect_cuda()

        if cuda["available"] and cuda["torch_cuda"]:
            return True

        if cuda["available"] and not cuda["torch_cuda"]:
            logger.warning(
                "NVIDIA GPU detected: %s (%s GB VRAM) "
                "but PyTorch does not see CUDA. "
                "Reinstall PyTorch with CUDA support.",
                cuda["gpu_name"],
                cuda["vram_total_gb"],
            )
            return False

        logger.warning("CUDA not available - falling back to CPU (very slow)")
        return False

    # ------------------------------------------------------------------
    # Internal: pipeline loading
    # ------------------------------------------------------------------

    def _load(
        self,
        model_path: str,
        model_type: str,
        mode: GenerationMode,
        precision: str,
        vram_profile: str,
        tiny_vae: bool,
        vae_path: str,
        sampler_name: str,
        schedule: str,
        loras: List[LoraRequest],
        model_family: str,
        workflow_profile: Optional[str],
    ):
        """Load a new pipeline from *model_path*.

        Handles both single-file (``.safetensors`` / ``.ckpt``) and
        Diffusers directory loading, applies VRAM optimisations, scheduler,
        and LoRA adapters.
        """
        t0 = time.time()

        # --- Symlink workaround for Windows -------------------------
        # huggingface_hub tries to create symlinks when caching downloads.
        # On Windows without Developer Mode / Admin, this crashes with
        # WinError 1314.  Setting this env var forces copies instead.
        os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

        is_single = os.path.isfile(model_path) and model_path.lower().endswith(
            (".safetensors", ".ckpt")
        )

        # --- torch dtype -------------------------------------------
        if precision == "fp16":
            torch_dtype = torch.float16
        elif precision == "bf16":
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float32

        if not self._check_cuda_or_warn():
            torch_dtype = torch.float32

        # --- Pipeline class -----------------------------------------
        # --- Pipeline class según modelo y modo ---------------------
        pipe_cls = self._get_pipeline_class(model_type, mode)
        family_spec = ConfigLoader.get_family_spec(model_family)
        logger.info(
            "Loading %s/%s %s from %s (dtype=%s)",
            model_family,
            model_type,
            mode.value,
            model_path,
            torch_dtype,
        )

        if family_spec is not None and not family_spec.supported:
            raise RuntimeError(
                family_spec.unsupported_reason
                or f"Model family {model_family!r} is not supported in this installation."
            )

        # --- Load ---------------------------------------------------
        try:
            if is_single:
                if model_type not in ("sd15", "sdxl"):
                    raise ValueError(
                        f"Single-file loading is not supported for {model_type}. "
                        "Use a Diffusers directory instead."
                    )
                pipe = pipe_cls.from_single_file(
                    model_path,
                    torch_dtype=torch_dtype,
                    safety_checker=None,
                )
            else:
                pipe = pipe_cls.from_pretrained(
                    model_path,
                    torch_dtype=torch_dtype,
                    safety_checker=None,
                )
        except OSError as exc:
            if "symlink" in str(exc).lower() or "1314" in str(exc):
                raise RuntimeError(
                    f"Failed to load model from {model_path}: Windows symlink error.\n\n"
                    "  huggingface_hub necesita crear symlinks para cachear descargas.\n"
                    "  En Windows necesitás:\n\n"
                    "    Opción 1: Ejecutar como Administrador\n"
                    "    Opción 2: Activar Developer Mode en Windows\n"
                    "               (Configuración → Privacidad y seguridad → Para desarrolladores)\n"
                    "    Opción 3: Setear variable de entorno (ya lo hicimos por vos):\n"
                    "               $env:HF_HUB_DISABLE_SYMLINKS = '1'\n\n"
                    f"  Error original: {exc}"
                ) from exc
            raise RuntimeError(
                f"Failed to load model from {model_path}: {exc}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model from {model_path}: {exc}"
            ) from exc

        # --- External VAE (takes precedence over embedded or tiny) --
        if vae_path and os.path.isfile(vae_path):
            try:
                from diffusers import AutoencoderKL
                pipe.vae = AutoencoderKL.from_single_file(
                    vae_path, torch_dtype=torch_dtype
                )
                logger.info("External VAE loaded: %s", vae_path)
            except Exception as exc:
                logger.warning(
                    "Failed to load external VAE %s: %s", vae_path, exc
                )

        # --- Tiny VAE (only if no external VAE) ---------------------
        if tiny_vae and not (vae_path and os.path.isfile(vae_path)):
            tiny_repo = TINY_VAE_MAP.get(model_type)
            if tiny_repo:
                try:
                    pipe.vae = AutoencoderTiny.from_pretrained(
                        tiny_repo, torch_dtype=torch_dtype
                    )
                    logger.info("Tiny VAE loaded: %s", tiny_repo)
                except Exception as exc:
                    logger.warning(
                        "Failed to load Tiny VAE %s: %s", tiny_repo, exc
                    )

        # --- VRAM profile -------------------------------------------
        # Keep balanced as close to ComfyUI speed as possible.
        # Only low VRAM mode should enable the slower slicing/offload path.
        _cuda_ok = False
        try:
            _cuda_ok = torch.cuda.is_available()
        except Exception:
            pass
        if _cuda_ok:
            def _apply_channels_last(module: Any, label: str) -> None:
                try:
                    if module is None:
                        return
                    module.to(memory_format=torch.channels_last)
                    logger.info("CUDA: %s moved to channels_last", label)
                except Exception as exc:
                    logger.info("CUDA: %s channels_last not applied (%s)", label, exc)

            def _set_eval_and_no_grad(module: Any, label: str) -> None:
                try:
                    if module is None:
                        return
                    if hasattr(module, "eval"):
                        module.eval()
                    if hasattr(module, "requires_grad_"):
                        module.requires_grad_(False)
                    logger.info("CUDA: %s set to eval/no_grad", label)
                except Exception as exc:
                    logger.info("CUDA: %s eval/no_grad not applied (%s)", label, exc)

            if vram_profile == "fast":
                # Everything on GPU, no offload
                pipe.to("cuda")
                _set_eval_and_no_grad(getattr(pipe, "unet", None), "unet")
                _set_eval_and_no_grad(getattr(pipe, "vae", None), "vae")
                _set_eval_and_no_grad(getattr(pipe, "text_encoder", None), "text_encoder")
                _set_eval_and_no_grad(getattr(pipe, "text_encoder_2", None), "text_encoder_2")
                _apply_channels_last(getattr(pipe, "unet", None), "unet")
                _apply_channels_last(getattr(pipe, "vae", None), "vae")
                # Opt-in speedups where available.
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                    logger.info("CUDA: xFormers attention enabled (fast profile)")
                except Exception as exc:
                    logger.info("CUDA: xFormers not enabled (%s)", exc)
                try:
                    if hasattr(pipe, "fuse_qkv_projections"):
                        pipe.fuse_qkv_projections()
                        logger.info("CUDA: QKV projections fused (fast profile)")
                except Exception as exc:
                    logger.info("CUDA: QKV fusion not available (%s)", exc)
                try:
                    if hasattr(torch.backends, "cuda"):
                        torch.backends.cuda.enable_flash_sdp(True)
                        torch.backends.cuda.enable_mem_efficient_sdp(True)
                        torch.backends.cuda.enable_math_sdp(False)
                        logger.info(
                            "CUDA: PyTorch SDPA tuned (flash=%s, mem_efficient=%s, math=%s)",
                            True,
                            True,
                            False,
                        )
                except Exception as exc:
                    logger.info("CUDA: SDPA tuning not fully available (%s)", exc)
                # Extra CUDA speed tweaks
                if precision == "fp16":
                    if hasattr(torch.backends.cuda, "matmul") and hasattr(
                        torch.backends.cuda.matmul, "allow_fp16_accumulation"
                    ):
                        torch.backends.cuda.matmul.allow_fp16_accumulation = True
                        logger.info("CUDA: fp16 accumulation enabled (fast profile)")
                    else:
                        logger.info(
                            "CUDA: fp16 accumulation not available in torch %s",
                            torch.__version__,
                        )
                torch.set_float32_matmul_precision("high")
                try:
                    torch.backends.cudnn.benchmark = True
                except Exception:
                    pass
                try:
                    if hasattr(torch.backends.cuda, "matmul"):
                        torch.backends.cuda.matmul.allow_tf32 = True
                except Exception:
                    pass
                logger.info("CUDA: float32 matmul precision = high (fast profile)")
            elif vram_profile == "balanced":
                pipe.to("cuda")
                _set_eval_and_no_grad(getattr(pipe, "unet", None), "unet")
                _set_eval_and_no_grad(getattr(pipe, "vae", None), "vae")
            elif vram_profile == "low":
                pipe.enable_attention_slicing()
                # enable_vae_slicing() deprecated since diffusers 0.30 → use vae.enable_slicing()
                try:
                    pipe.vae.enable_slicing()
                except AttributeError:
                    pipe.enable_vae_slicing()  # fallback for older diffusers
                pipe.enable_model_cpu_offload()
        elif vram_profile == "low":
            pipe.enable_attention_slicing()
            try:
                pipe.vae.enable_slicing()
            except AttributeError:
                pipe.enable_vae_slicing()

        # --- Sampler / Schedule (skip for FLUX) ----------------------
        if model_type != "flux":
            self._apply_sampler(pipe, sampler_name, schedule)

        # --- LoRAs --------------------------------------------------
        self._apply_loras(pipe, loras)

        def _component_device(component: Any) -> str:
            try:
                if component is None:
                    return "none"
                if hasattr(component, "device"):
                    return str(component.device)
                params = getattr(component, "parameters", None)
                if callable(params):
                    first_param = next(component.parameters(), None)
                    if first_param is not None:
                        return str(first_param.device)
            except Exception:
                pass
            return "unknown"

        elapsed = time.time() - t0
        logger.info("Model loaded in %.2fs", elapsed)
        logger.info(
            "Pipeline devices | unet=%s | text_encoder=%s | text_encoder_2=%s | vae=%s | scheduler=%s",
            _component_device(getattr(pipe, "unet", None)),
            _component_device(getattr(pipe, "text_encoder", None)),
            _component_device(getattr(pipe, "text_encoder_2", None)),
            _component_device(getattr(pipe, "vae", None)),
            type(getattr(pipe, "scheduler", None)).__name__ if getattr(pipe, "scheduler", None) else "none",
        )

        try:
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1024**3
                total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                logger.info("VRAM: %.2fGB / %.2fGB", allocated, total)
        except Exception:
            pass

        return pipe

    # ------------------------------------------------------------------
    # Internal: model path / type resolution
    # ------------------------------------------------------------------

    def _resolve_model_path(
        self, request: GenerateRequest, settings: Any
    ) -> str:
        """Resolve effective model path by precedence.

        Precedence: ``request.model_path`` > ``request.model`` (settings lookup)
        > ``settings.default_model``.

        If the resolved path is a directory and ``settings.default_model``
        names a ``.safetensors`` file inside it, the combined path is used.
        """
        # Lazy import to avoid circular dependency at module level.
        from v_imagen_generator.config import ConfigLoader  # fmt: skip

        resolved = ConfigLoader.resolve_model_path(
            settings,
            model_name=request.model,
            model_path=request.model_path,
        )
        if resolved is None:
            raise ValueError(
                "Could not resolve model path. "
                "Provide model_path, a valid model name, or set default_model in settings."
            )

        # Resolve dir + default_model.safetensors
        if settings and hasattr(settings, "default_model"):
            default = getattr(settings, "default_model", None)
            if default and os.path.isdir(resolved):
                combined = os.path.join(resolved, default)
                if os.path.isfile(combined):
                    logger.info(
                        "Resolved directory + default_model → %s", combined
                    )
                    return combined

        return resolved

    def _resolve_model_type(
        self,
        request: GenerateRequest,
        model_path: str,
        settings: Any,
    ) -> str:
        """Determine model type from request, settings, or auto-detection."""
        # Check request-level model_type override
        req_type = getattr(request, "model_type", "auto")
        if req_type and req_type != "auto":
            return req_type

        family = self._resolve_model_family(request, model_path, settings)
        family_spec = ConfigLoader.get_family_spec(family)
        if family_spec is not None:
            return family_spec.model_type

        # Check settings.models entry for the resolved model name
        if request.model and settings and hasattr(settings, "models"):
            entry = settings.models.get(request.model)
            if isinstance(entry, dict) and "type" in entry:
                return entry["type"]

        # Auto-detect
        return self._detect_type(model_path)

    def _resolve_model_family(
        self,
        request: GenerateRequest,
        model_path: str,
        settings: Any,
    ) -> str:
        """Determine a more specific model family from request, settings, or heuristics."""
        req_family = getattr(request, "model_family", None)
        if req_family:
            return req_family

        if request.model and settings and hasattr(settings, "models"):
            entry = settings.models.get(request.model)
            if isinstance(entry, dict):
                family = entry.get("family")
                if family:
                    return family

        hint_sources = [
            getattr(request, "model", "") or "",
            os.path.basename(model_path) if model_path else "",
            model_path or "",
        ]
        hint = " ".join(hint_sources).lower()
        if "illustrious" in hint:
            return "illustrious_sdxl"
        if "pony" in hint:
            return "pony_sdxl"
        if "zimage" in hint:
            return "zimage_turbo"
        if "sdxl" in hint or "xl" in hint:
            return "sdxl"
        return "sd15"

    # ------------------------------------------------------------------
    # Internal: model type auto-detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_type(model_path: str) -> str:
        """Auto-detect model type from filesystem metadata.

        Priority:
        1. ``model_index.json`` (diffusers directories)
        2. safetensors header metadata / tensor names (single files)
        3. filename heuristics (``\"xl\"`` in name)
        4. file size (SDXL > 4 GB)
        """
        if not os.path.isdir(model_path):
            # --- Single file: read safetensors header ------------------
            if model_path.lower().endswith(".safetensors"):
                detected = ModelManager._detect_from_safetensors(model_path)
                if detected:
                    return detected

            # --- Filename heuristic ------------------------------------
            filename = os.path.basename(model_path).lower()
            if "illustrious" in filename:
                return "sdxl"
            if "xl" in filename:
                return "sdxl"

            # --- File size fallback ------------------------------------
            try:
                size_gb = os.path.getsize(model_path) / (1024**3)
                if size_gb > 4.0:
                    logger.info(
                        "Detected sdxl by file size (%.1f GB > 4 GB)", size_gb
                    )
                    return "sdxl"
            except OSError:
                pass
            return "sd15"

        # --- model_index.json (diffusers directory) --------------------
        index_path = os.path.join(model_path, "model_index.json")
        if os.path.isfile(index_path):
            try:
                with open(index_path, "r") as f:
                    index_data = json.load(f)
                raw = json.dumps(index_data)
                if "FluxPipeline" in raw:
                    return "flux"
                if "StableDiffusionXLPipeline" in raw:
                    return "sdxl"
                if "StableDiffusion3Pipeline" in raw:
                    return "sd3"
            except Exception:
                pass

        # --- Directory structure fallback ---------------------------
        has_unet = os.path.isdir(os.path.join(model_path, "unet"))
        has_transformer = os.path.isdir(os.path.join(model_path, "transformer"))

        if has_transformer:
            return "flux"
        if has_unet and os.path.isdir(os.path.join(model_path, "text_encoder_2")):
            return "sdxl"
        if has_unet:
            return "sd15"

        return "sd15"

    @staticmethod
    def _detect_from_safetensors(model_path: str) -> Optional[str]:
        """Read safetensors file header to determine model architecture.

        Checks:
        - ``__metadata__`` for architecture tags
        - Tensor key prefixes: ``conditioner.*`` → sdxl, ``cond_stage_model.*`` → sd15
        """
        try:
            with open(model_path, "rb") as f:
                header_len = int.from_bytes(f.read(8), "little")
                if header_len <= 0 or header_len > 50 * 1024 * 1024:
                    return None
                header_bytes = f.read(header_len)
                header = json.loads(header_bytes)

            # --- Check __metadata__ ------------------------------------
            meta = header.get("__metadata__", {})
            arch = (meta.get("modelspec.architecture") or "").lower()
            if "xl" in arch:
                return "sdxl"
            if "sd1" in arch or "sd15" in arch:
                return "sd15"

            # --- Check tensor key prefixes -------------------------------
            # SDXL has `conditioner.embedders.N.*` tensors
            # SD15 has `cond_stage_model.transformer.*` tensors
            has_conditioner = any(k.startswith("conditioner.") for k in header if k != "__metadata__")
            has_cond_stage = any(k.startswith("cond_stage_model.") for k in header if k != "__metadata__")

            if has_conditioner and not has_cond_stage:
                logger.info("Detected sdxl by tensor prefix (conditioner.*)")
                return "sdxl"
            if has_cond_stage and not has_conditioner:
                logger.info("Detected sd15 by tensor prefix (cond_stage_model.*)")
                return "sd15"

            # Ambiguous — let caller fall through to other heuristics
            return None

        except Exception:
            logger.debug("Could not read safetensors header from %s", model_path)
            return None

    # ------------------------------------------------------------------
    # Internal: pipeline class selection
    # ------------------------------------------------------------------

    @staticmethod
    def _get_pipeline_class(model_type: str, mode: GenerationMode) -> type:
        """Retorna la clase de pipeline según tipo de modelo y modo.

        SD 1.5 → StableDiffusionPipeline / StableDiffusionImg2ImgPipeline
        SDXL   → StableDiffusionXLPipeline / StableDiffusionXLImg2ImgPipeline
        """
        if model_type in PIPELINE_MAP:
            base_cls = PIPELINE_MAP[model_type]
            if mode == GenerationMode.IMAGE_TO_IMAGE:
                if model_type == "sdxl":
                    return StableDiffusionXLImg2ImgPipeline
                return StableDiffusionImg2ImgPipeline
            return base_cls
        if mode == GenerationMode.IMAGE_TO_IMAGE:
            if model_type == "sdxl":
                return StableDiffusionXLImg2ImgPipeline
            return StableDiffusionImg2ImgPipeline
        # TEXT_TO_IMAGE (default)
        if model_type == "sdxl":
            return StableDiffusionXLPipeline
        return StableDiffusionPipeline

    # ------------------------------------------------------------------
    # Internal: in-place hot-swaps
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_sampler(pipeline, sampler_name: str, schedule: str = "normal") -> None:
        """Swap the sampler+scheduler on *pipeline* in-place.

        *sampler_name* es el algoritmo (euler, dpmpp_2m, heun, etc.)
        *schedule* es el sigma schedule (normal, karras, exponential, beta, sgm_uniform).

        FLUX pipelines son saltados porque requieren FlowMatchEulerDiscreteScheduler.
        """
        sched_cls = SCHEDULER_MAP.get(sampler_name)
        if sched_cls is None:
            logger.warning(
                "Unknown sampler %r, falling back to Euler", sampler_name
            )
            sched_cls = EulerDiscreteScheduler

        config = pipeline.scheduler.config
        extra_kwargs: Dict[str, Any] = {}

        # Mapeo de sigma schedules a kwargs de diffusers
        if schedule == "karras":
            extra_kwargs["use_karras_sigmas"] = True
        elif schedule == "exponential":
            extra_kwargs["use_exponential_sigmas"] = True
        elif schedule == "beta":
            extra_kwargs["use_beta_sigmas"] = True
        elif schedule == "sgm_uniform":
            extra_kwargs["timestep_spacing"] = "trailing"
        # "simple" y "normal" son el default (sin kwargs extra)

        # DPM++ 2M SDE usa algorithm_type distinto
        if sampler_name == "dpmpp_2m_sde":
            extra_kwargs["algorithm_type"] = "sde-dpmsolver++"

        if extra_kwargs:
            pipeline.scheduler = sched_cls.from_config(config, **extra_kwargs)
            logger.debug(
                "Sampler %s with schedule %s (%s)",
                sampler_name,
                schedule,
                ", ".join(extra_kwargs),
            )
        else:
            pipeline.scheduler = sched_cls.from_config(config)
            logger.debug("Sampler %s (schedule %s)", sampler_name, schedule)

    @staticmethod
    def _apply_loras(pipeline, loras: List[LoraRequest]) -> None:
        """Apply (or clear) LoRA adapters on *pipeline* in-place.

        Always calls ``unload_lora_weights()`` first to prevent adapter
        accumulation, then loads the new set.
        """
        pipeline.unload_lora_weights()
        if not loras:
            logger.debug("LoRA adapters cleared")
            return

        adapter_names: List[str] = []
        for idx, lora in enumerate(loras):
            adapter_name = lora.adapter_name or f"lora_{idx}"
            if not os.path.isfile(lora.path):
                raise FileNotFoundError(f"LoRA file not found: {lora.path}")
            pipeline.load_lora_weights(lora.path, adapter_name=adapter_name)
            adapter_names.append(adapter_name)

        weights = [lora.weight for lora in loras]
        pipeline.set_adapters(adapter_names, adapter_weights=weights)
        logger.debug("LoRA adapters applied: %s", list(zip(adapter_names, weights)))

    # ------------------------------------------------------------------
    # Internal: cleanup
    # ------------------------------------------------------------------

    def _unload(self) -> None:
        """Release the current pipeline and clear GPU memory."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        self.current_key = None
        self._current_sampler = None
        self._current_schedule = "normal"
        self._current_loras = []
        self._current_model_type = None
        self._current_model_family = None
        self._current_workflow_profile = None
        self._current_family_supported = True
        self._current_family_reason = None
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                logger.debug("GPU memory cleared")
        except Exception:
            pass
