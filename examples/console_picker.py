#!/usr/bin/env python3
"""Consola interactiva para generar imágenes con v_imagen_generator.

Elegís un checkpoint, uno o dos LoRAs opcionales, un prompt y generás
una imagen con nombre GUID en el directorio actual.

Uso:
    cd examples
    python console_picker.py

O desde la raíz del proyecto:
    python -m examples.console_picker
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

# Asegurar que el proyecto sea importable desde este script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from v_imagen_generator import (
    VImagenGenerator,
    GenerateRequest,
    LoraRequest,
    ProgressEvent,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

import json

CONFIG_PATH = PROJECT_ROOT / "config.json"
try:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        _cfg = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    _cfg = {}

CHECKPOINTS_DIR = Path(_cfg.get("checkpoints_dir", "C:/_IA/ComfyUI/ComfyUI/models/checkpoints"))
LORAS_DIR = Path(_cfg.get("loras_dir", "C:/_IA/ComfyUI/ComfyUI/models/loras"))
VAE_DIR = Path(_cfg.get("vaes_dir", "C:/_IA/ComfyUI/ComfyUI/models/vae"))
OUTPUT_DIR = PROJECT_ROOT / _cfg.get("output_dir", ".output")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def scan_safetensors(directory: Path) -> list[Path]:
    """Scan a directory for .safetensors files, return sorted."""
    if not directory.is_dir():
        print(f"  [!] Directorio no encontrado: {directory}")
        return []
    return sorted(directory.glob("*.safetensors"))


def pick_item(
    items: list[Path],
    label: str,
    allow_none: bool = False,
) -> Path | None:
    """Show a numbered menu and let the user pick one item."""
    if not items:
        print(f"\n  [!] No hay archivos .safetensors en {label}.")
        return None if allow_none else None

    print(f"\n┌─── {label} ───────────────────────────────")
    for i, item in enumerate(items, 1):
        name = item.stem  # sin extensión
        size = item.stat().st_size / (1024**3)
        print(f"│  {i:>2}. {name}")
        print(f"│      {size:.1f} GB  › {item.parent.name}/{item.name}")
    if allow_none:
        print(f"│  {len(items) + 1}. <ninguno>")
    print(f"└────────────────────────────────────────────")

    while True:
        try:
            choice = input(f"  Elegí (1-{len(items) + (1 if allow_none else 0)}): ").strip()
            if not choice:
                continue
            choice = int(choice)
            if 1 <= choice <= len(items):
                return items[choice - 1]
            if allow_none and choice == len(items) + 1:
                return None
            print(f"  Número inválido. Ingresá 1-{len(items) + (1 if allow_none else 0)}.")
        except ValueError:
            print("  Ingresá un número.")


def pick_loras(loras: list[Path]) -> list[LoraRequest]:
    """Let the user pick 0, 1, or 2 LoRAs with weights."""
    if not loras:
        print("\n  [i] No hay LoRAs disponibles.")
        return []

    while True:
        try:
            count = input("\n  ¿Cuántos LoRAs querés usar? (0-2): ").strip() or "0"
            count = int(count)
            if 0 <= count <= 2:
                break
            print("  Solo 0, 1 o 2.")
        except ValueError:
            print("  Ingresá un número.")

    selected: list[LoraRequest] = []
    for i in range(count):
        lora = pick_item(loras, f"LoRA {i + 1}")
        if lora is None:
            continue
        while True:
            try:
                w = input(
                    f"  Peso para '{lora.stem}' (0.0=no efecto, 0.6=sutil, 1.0=completo, max 2.0) [0.8]: "
                ).strip()
                weight = float(w) if w else 0.8
                if 0.0 <= weight <= 2.0:
                    break
                print("  El peso debe estar entre 0.0 y 2.0.")
            except ValueError:
                print("  Ingresá un número (ej: 0.8).")
        selected.append(LoraRequest(path=str(lora), weight=weight))

    return selected


def on_progress(event: ProgressEvent) -> None:
    """Print a compact progress bar."""
    bar_len = 30
    filled = int(bar_len * event.percent / 100)
    bar = "█" * filled + "░" * (bar_len - filled)
    print(f"\r  [{bar}] {event.percent:3.0f}%  {event.message}", end="", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    print("╔══════════════════════════════════════════╗")
    print("║   v_imagen_generator — Console Picker    ║")
    print("╚══════════════════════════════════════════╝")

    # --- Scan (una sola vez) ---
    checkpoints = scan_safetensors(CHECKPOINTS_DIR)
    loras = scan_safetensors(LORAS_DIR)

    if not checkpoints:
        print(f"\n❌ No se encontraron checkpoints en:\n   {CHECKPOINTS_DIR}")
        print("   Asegurate de que la ruta existe y tiene archivos .safetensors.")
        sys.exit(1)

    # --- Pick checkpoint (una sola vez) ---
    checkpoint = pick_item(checkpoints, "CHECKPOINTS")
    if checkpoint is None:
        print("No se seleccionó ningún checkpoint.")
        sys.exit(1)
    print(f"\n  ✓ Checkpoint: {checkpoint.name}")

    # --- Detectar tipo de modelo ---
    size_gb = checkpoint.stat().st_size / (1024**3)
    name_lower = checkpoint.stem.lower()
    detected_type = "sdxl" if "xl" in name_lower or size_gb > 4.0 else "sd15"
    print(f"     Tamaño: {size_gb:.1f} GB  |  Tipo detectado: {detected_type}")
    model_type = input(f"  Tipo de modelo [sd15/sdxl] (default {detected_type}): ").strip() or detected_type
    while model_type not in ("sd15", "sdxl"):
        model_type = input("  Tipo inválido. Elegí sd15 o sdxl: ").strip() or detected_type

    # --- Pick LoRAs (una sola vez) ---
    selected_loras = pick_loras(loras)
    if selected_loras:
        for lr in selected_loras:
            print(f"  ✓ LoRA: {Path(lr.path).stem} (peso: {lr.weight})")

    # --- VAE opcional ---
    vaes = scan_safetensors(VAE_DIR)
    selected_vae: Path | None = None
    if vaes:
        selected_vae = pick_item(vaes, "VAE (opcional)", allow_none=True)
        if selected_vae:
            print(f"  ✓ VAE: {selected_vae.stem}")

    # --- Output dir ---
    output_dir = OUTPUT_DIR
    output_dir.mkdir(exist_ok=True)

    # --- Build generator (una sola vez — el modelo queda cargado) ---
    import tempfile

    config_data: dict = {
        "models_directory": str(CHECKPOINTS_DIR),
        "output_directory": str(output_dir),
        "default_model": None,
        "default_scheduler": "euler",
        "device": "cuda",
        "torch_dtype": "fp16",
        "vram_profile": "balanced",
        "save_metadata": True,
        "auto_create_output_dir": False,
        "models": {},
        "model_defaults": {},
    }

    tmp_cfg = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, encoding="utf-8"
        ) as f:
            json.dump(config_data, f, indent=2)
            tmp_cfg = f.name

        generator = VImagenGenerator.from_json(tmp_cfg)

        # --- Mostrar CUDA status ---
        import torch
        cuda_avail = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"
        print(f"\n  ⚡ Dispositivo: {device_name}  |  CUDA: {'✅' if cuda_avail else '❌'}")

    except Exception as e:
        print(f"\n❌ Error al crear el generador: {e}")
        sys.exit(1)

    # --- Default params (se mantienen entre generaciones) ---
    default_steps = 20
    default_cfg = 7.0
    default_width = 512
    default_height = 512
    default_sched = "normal"
    default_sampler = "euler"
    default_clip_skip = 0
    default_batch = 1
    default_profile = "balanced"
    default_strength = 0.75
    default_resize = "fit"
    valid_samplers = ["ddim", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_sde", "euler", "euler_a", "heun", "unipc"]

    # --- Loop de generación ---
    while True:
        print("\n" + "─" * 55)

        # --- Imagen de referencia (img2img) ---
        ref_image = None
        ref_choice = input("\n  ¿Usar imagen de referencia? (s/N): ").strip().lower()
        if ref_choice in ("s", "si", "y", "yes"):
            ref_path = input("  Ruta de la imagen: ").strip().replace('"', "")
            while ref_path and not os.path.isfile(ref_path):
                ref_path = input(f"  Archivo no encontrado. Ingresá la ruta correcta: ").strip().replace('"', "")
            if ref_path and os.path.isfile(ref_path):
                ref_image = Path(ref_path)

                strength_str = input(f"  Strength 0.0-1.0 (default {default_strength}): ").strip()
                if strength_str:
                    try:
                        default_strength = max(0.0, min(1.0, float(strength_str)))
                    except ValueError:
                        pass

                resize = input(f"  Resize mode [fit/crop/stretch/none] (default {default_resize}): ").strip() or default_resize
                while resize not in ("fit", "crop", "stretch", "none"):
                    resize = input("  Modo inválido. Elegí fit, crop, stretch o none: ").strip() or default_resize
                default_resize = resize

        # --- Prompts (nuevos cada vez) ---
        prompt = input("\n  Prompt positivo: ").strip()
        while not prompt:
            prompt = input("  El prompt no puede estar vacío: ").strip()

        negative = input("  Prompt negativo (opcional, Enter para omitir): ").strip() or None

        # --- Params (con valores anteriores como default) ---
        while True:
            steps_str = input(f"  Steps (default {default_steps}): ").strip()
            if not steps_str:
                break
            try:
                default_steps = int(steps_str)
                break
            except ValueError:
                print("  Ingresá un número entero.")

        while True:
            cfg_str = input(f"  CFG Scale (default {default_cfg}): ").strip()
            if not cfg_str:
                break
            try:
                default_cfg = float(cfg_str)
                break
            except ValueError:
                print("  Ingresá un número (ej: 7.0).")

        while True:
            w_str = input(f"  Resolución (default {default_width}x{default_height}): ").strip()
            if not w_str:
                break
            parts = w_str.lower().replace("×", "x").split("x")
            if len(parts) == 2:
                try:
                    default_width = max(64, int(parts[0]))
                    default_height = max(64, int(parts[1]))
                    break
                except ValueError:
                    print("  Formato inválido. Usá ancho x alto ej: 1024x1024")
            elif len(parts) == 1:
                try:
                    v = max(64, int(parts[0]))
                    default_width = v
                    default_height = v
                    break
                except ValueError:
                    print("  Ingresá un número.")
            else:
                print("  Formato inválido. Usá ancho x alto ej: 1024x1024")

        sampler = input(f"  Sampler {valid_samplers} (default {default_sampler}): ").strip() or default_sampler
        while sampler not in valid_samplers:
            sampler = input(f"  Sampler inválido. Elegí entre {valid_samplers}: ").strip() or default_sampler
        default_sampler = sampler

        valid_schedules = ["normal", "simple", "karras", "exponential", "beta", "sgm_uniform"]
        sched = input(f"  Schedule {valid_schedules} (default {default_sched}): ").strip() or default_sched
        while sched not in valid_schedules:
            sched = input(f"  Schedule inválido. Elegí entre {valid_schedules}: ").strip() or default_sched
        default_sched = sched

        clip_str = input(f"  CLIP stop_at_layer (0=ninguno, -1=última, -2=saltea 1... -24=primera, default {default_clip_skip}): ").strip()
        if clip_str:
            try:
                val = int(clip_str)
                if val == 0 or (-24 <= val <= -1):
                    default_clip_skip = val
                else:
                    print("  El valor debe ser 0, o entre -24 y -1.")
            except ValueError:
                pass

        # --- Batch limit según modelo ---
        max_batch = 4 if model_type == "sd15" else 1
        if model_type == "sdxl" and default_batch > 1:
            default_batch = 1
            print(f"  ⚠️ SDXL: batch limitado a 1 para evitar OOM en RTX 3050")

        while True:
            hint = f" (máx {max_batch} para {model_type})" if max_batch > 1 else ""
            batch_str = input(f"  Cantidad de imágenes (default {default_batch}){hint}: ").strip()
            if not batch_str:
                break
            try:
                val = int(batch_str)
                if val > max_batch:
                    print(f"  ⚠️ Máximo {max_batch} para {model_type} (VRAM). Usando {max_batch}.")
                    default_batch = max_batch
                else:
                    default_batch = max(1, val)
                break
            except ValueError:
                print("  Ingresá un número entero.")

        valid_profiles = ["balanced", "fast"]
        profile = input(
            f"  Perfil VRAM {valid_profiles} (default {default_profile}): "
        ).strip() or default_profile
        while profile not in valid_profiles:
            profile = input(
                f"  Perfil inválido. Elegí entre {valid_profiles}: "
            ).strip() or default_profile
        default_profile = profile

        # --- Generate ---
        guid = str(uuid.uuid4())
        print(f"\n  Generando {guid}.png …")

        request = GenerateRequest(
            prompt=prompt,
            negative_prompt=negative,
            model_path=str(checkpoint),
            model_type=model_type,
            loras=selected_loras,
            vae_path=str(selected_vae) if selected_vae else None,
            reference_image=str(ref_image) if ref_image else None,
            strength=default_strength if ref_image else 0.75,
            resize_mode=default_resize if ref_image else "fit",
            output_dir=str(output_dir),
            filename_prefix=guid,
            width=default_width,
            height=default_height,
            steps=default_steps,
            cfg_scale=default_cfg,
            seed=-1,
            sampler=default_sampler,
            scheduler=default_sched,
            clip_skip=0,
            stop_at_clip_layer=default_clip_skip,
            batch_size=default_batch,
            vram_profile=default_profile,
            save_metadata=True,
            return_pil=False,
        )

        try:
            print()
            result = await generator.generate_once(request, on_progress=on_progress)
            print()

            if result.images:
                for img in result.images:
                    print(f"\n✅ {img.path}")
                    print(f"   Seed: {img.seed}  |  {img.width}x{img.height}")
                print(f"   Tiempo total: {result.elapsed_seconds:.1f}s")
            else:
                print("\n⚠️  La generación no produjo imágenes.")

        except Exception as e:
            print(f"\n❌ Error: {e}")

        # --- ¿Otra? ---
        again = input("\n  ¿Generar otra imagen? (s/N): ").strip().lower()
        if again not in ("s", "si", "y", "yes"):
            break

    # --- Cleanup ---
    print("\n  Liberando modelo de VRAM…")
    await generator.unload_model()
    print("  ¡Hasta luego! 👋")

    if tmp_cfg:
        try:
            os.unlink(tmp_cfg)
        except OSError:
            pass


if __name__ == "__main__":
    asyncio.run(main())
