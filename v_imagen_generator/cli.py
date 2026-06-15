from __future__ import annotations

import argparse
import logging
import sys
from typing import Any, Dict, List, Optional

from v_imagen_generator.config import ConfigLoader
from v_imagen_generator.engine import VImagenGenerator
from v_imagen_generator.request import GenerateRequest, LoraRequest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="v-imagen-generator",
        description="Generate images locally using Diffusers pipelines.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to JSON config file (required unless all args provided).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Logical model name (key in settings.models).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Direct path to model weights (takes precedence over --model).",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default=None,
        choices=["sd15", "sdxl", "auto"],
        help="Model type override (default: auto-detect).",
    )
    parser.add_argument(
        "--default-model",
        type=str,
        default=None,
        help="Default model name when request does not specify one.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Positive text prompt (required).",
    )
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default=None,
        help="Negative / undesired prompt.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Output image width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Output image height in pixels.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of inference steps.",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="Classifier-free guidance scale (cfg).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed. -1 for random.",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default=None,
        choices=["euler", "euler_a", "dpmpp_2m", "unipc"],
        help="Scheduler name.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory (overrides config).",
    )
    parser.add_argument(
        "--filename-prefix",
        type=str,
        default=None,
        help="Prefix for output filenames.",
    )
    parser.add_argument(
        "--lora-1",
        type=str,
        default=None,
        help="Path to first LoRA adapter (.safetensors).",
    )
    parser.add_argument(
        "--lora-1-weight",
        type=float,
        default=None,
        help="Weight for first LoRA adapter.",
    )
    parser.add_argument(
        "--lora-2",
        type=str,
        default=None,
        help="Path to second LoRA adapter (.safetensors).",
    )
    parser.add_argument(
        "--lora-2-weight",
        type=float,
        default=None,
        help="Weight for second LoRA adapter.",
    )
    parser.add_argument(
        "--vram-profile",
        type=str,
        default=None,
        choices=["fast", "balanced", "low"],
        help="VRAM optimisation profile.",
    )
    parser.add_argument(
        "--use-tiny-vae",
        action="store_true",
        default=None,
        help="Use Tiny VAE (TAESD/TAESDXL) to reduce VRAM usage.",
    )
    parser.add_argument(
        "--extreme-low-vram",
        action="store_true",
        default=None,
        help="Enable sequential CPU offload for very low VRAM.",
    )

    return parser


def parse_loras(args: argparse.Namespace) -> List[LoraRequest]:
    loras: List[LoraRequest] = []
    for idx in (1, 2):
        path = getattr(args, f"lora_{idx}", None)
        if path:
            weight = getattr(args, f"lora_{idx}_weight", None) or 1.0
            loras.append(LoraRequest(path=path, weight=weight))
    return loras


def build_cli_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}

    config_map: Dict[str, str] = {
        "model": "default_model",
        "output": "output_directory",
        "scheduler": "default_scheduler",
        "vram_profile": "vram_profile",
    }

    for cli_key, config_key in config_map.items():
        val = getattr(args, cli_key, None)
        if val is not None:
            overrides[config_key] = val

    for key in ("width", "height", "steps", "seed"):
        val = getattr(args, key, None)
        if val is not None:
            overrides[key] = val

    return overrides


def _print_progress(step: int, total_steps: int, percent: float, message: str) -> None:
    bar_len = 30
    filled = int(bar_len * percent / 100.0)
    bar = "█" * filled + "░" * (bar_len - filled)
    print(
        f"\r   [{bar}] {percent:5.1f}%  {message}",
        end="",
        flush=True,
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    if args.config:
        cli_overrides = build_cli_overrides(args)
        settings = ConfigLoader.merge_json_cli(args.config, cli_overrides)
    else:
        settings = ConfigLoader._from_dict(build_cli_overrides(args))

    loras = parse_loras(args)

    request = GenerateRequest(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        model=args.model,
        model_path=getattr(args, "model_path", None),
        width=args.width or 512,
        height=args.height or 512,
        steps=args.steps or 25,
        cfg_scale=args.guidance_scale or 7.0,
        seed=args.seed,
        scheduler=args.scheduler or "euler",
        loras=loras,
        output_dir=args.output,
        filename_prefix=args.filename_prefix or "image",
        vram_profile=args.vram_profile or "balanced",
        tiny_vae=bool(args.use_tiny_vae),
        model_type=args.model_type or "auto",
    )

    generator = VImagenGenerator(settings)

    print(f"Generating image for prompt: {request.prompt!r}")
    print(f"   Model: {args.model or '(from config)'}")
    print(f"   Sampler: {request.sampler}, Schedule: {request.scheduler}")
    print(f"   Size: {request.width}x{request.height}")
    print()

    try:
        result = generator.generate(
            request,
            on_progress=_print_progress,
        )
    except RuntimeError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(130)

    print()
    for img in result.images:
        print(f"Saved: {img.path}")
    print(f"Elapsed: {result.elapsed_seconds:.2f}s")

    generator.unload_model()


if __name__ == "__main__":
    main()
