# Proposal: v1 — v_imagen_generator core library

## Intent

Build the initial core of `v_imagen_generator`, a reusable Python library for local image generation using Diffusers. Generate images with SD 1.5 and SDXL (single-file `.safetensors` and diffusers directories), with async event streaming, pipeline cache, scheduler/LoRA hot-swap, VRAM profiles for RTX 3050 8GB, and PNG+JSON metadata.

## Scope

### In Scope
- VImagenGenerator public API (`from_json`, `generate`, `generate_once`)
- GenerateRequest / LoraRequest dataclasses with validation
- Async event streaming (queued → loading → progress → completed → error)
- ModelManager singleton with pipeline cache and hot-swap (scheduler in-place, LoRA reload in-place)
- SD 1.5 + SDXL support (single-file `.safetensors` and diffusers directories)
- 1-2 LoRA adapters with `unload_lora_weights` cleanup
- VRAM profiles: fast, balanced, low
- Scheduler map: euler, euler_a, dpmpp_2m, unipc
- ConfigLoader: JSON file + CLI overrides with model_defaults per type
- CancellationToken for cancellation
- PNG embedded metadata + JSON sidecar
- OutputManager with auto directory creation
- FakePipeline for tests (no GPU needed)
- CLI thin layer (`v-imagen-generator generate`)
- Tests: unit tests without GPU + integration with FakePipeline

### Out of Scope
- FLUX and SD3 (phase 2)
- ControlNet, img2img, inpainting
- WebSocket progress
- REPL mode
- Global output manifest
- Complex model registry

## Capabilities

### New Capabilities
- `image-generation`: Async text-to-image generation with progress events, pipeline cache, scheduler/LoRA hot-swap, VRAM optimization
- `image-metadata`: PNG embedded metadata + JSON sidecar with full generation params

### Modified Capabilities
- None (greenfield project)

## Approach

Python package at repo root. Start with 8 files, refactor to modules later. Async generator yields typed dataclass events. Singleton ModelManager caches one pipeline; scheduler and LoRAs change in-place without reloading. VRAM via enable_attention_slicing + enable_vae_slicing + enable_model_cpu_offload.

## Affected Areas

| Area | Impact | Description |
|------|--------|-------------|
| `v_imagen_generator/` | New | Package root with 8 files |

## Risks

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| Over-engineering for v1 | Medium | Started with 8 files, plan_v1.md as destino |
| Diffusers API changes | Low | Pin diffusers>=0.30.0 in requirements |
| RTX 3050 OOM | Medium | VRAM profiles + validation guards |

## Rollback Plan

Remove `v_imagen_generator/` directory and revert any changes to project config.

## Dependencies

- diffusers>=0.30.0, torch, transformers, accelerate, safetensors, Pillow, peft

## Success Criteria

- [ ] `VImagenGenerator.from_json()` loads config
- [ ] `generate_once()` returns GenerateResult with image path
- [ ] `generate()` streams progress events 0→100%
- [ ] Pipeline cache reuses on same model, hot-swaps scheduler/LoRA without reload
- [ ] CancellationToken stops generation mid-step
- [ ] PNG metadata + JSON written and readable
- [ ] All tests pass without GPU
