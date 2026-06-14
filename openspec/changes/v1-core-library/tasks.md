# Tasks: v1-core-library

## Review Workload Forecast

| Field | Value |
|-------|-------|
| Estimated changed lines | ~1,160 |
| 400-line budget risk | High |
| Chained PRs recommended | Yes |
| Suggested split | PR 1: Foundation → PR 2: Core + CLI → PR 3: Tests |
| Delivery strategy | ask-on-risk |
| Chain strategy | stacked-to-main |

Decision needed before apply: Yes (resolved — ask-on-risk → stacked-to-main, PR 1 done)
Chained PRs recommended: Yes
Chain strategy: stacked-to-main
400-line budget risk: High (PR 1 within boundary)

### Suggested Work Units

| Unit | Goal | Likely PR | Notes |
|------|------|-----------|-------|
| 1 | Foundation: types, config, output | PR 1 | request.py, result.py, config.py, output.py, \_\_init\_\_.py + tests |
| 2 | Core: model_manager, generator, engine, CLI | PR 2 | model_manager.py, generator.py, engine.py, cli.py, requirements.txt + tests |
| 3 | Integration tests + final polish | PR 3 | Remaining test coverage, verify all spec scenarios |

## Phase 1: Foundation

- [x] 1.1 Create `v_imagen_generator/__init__.py` with public API exports (GenerateRequest, events, result types, ConfigLoader, OutputManager)
- [x] 1.2 Create `v_imagen_generator/request.py` with GenerateRequest, LoraRequest, CancellationToken dataclasses + field validation
- [x] 1.3 Create `v_imagen_generator/result.py` with GenerateResult, ImageArtifact, all event dataclasses (ProgressEvent, CompletedEvent, ErrorEvent, CancelledEvent)
- [x] 1.4 Create `v_imagen_generator/config.py` with Settings dataclass, ConfigLoader (JSON + CLI merge), model_defaults per model type, torch_dtype mapping, model resolution precedence

## Phase 2: Core

- [x] 2.1 Create `v_imagen_generator/model_manager.py` — singleton ModelManager, PipelineKey, pipeline cache, scheduler/LoRA in-place hot-swap, model resolution precedence
- [x] 2.2 Create `v_imagen_generator/generator.py` — DiffusionGenerator with async event pipeline, VRAM profile application (fast/balanced/low), CancellationToken checking per step
- [x] 2.3 Create `v_imagen_generator/output.py` — OutputManager: auto directory creation, PNG metadata (PngInfo tEXt), JSON sidecar, file naming, metadata round-trip

## Phase 3: Integration

- [x] 3.1 Create `v_imagen_generator/engine.py` — VImagenGenerator: from_json, generate async iterator, generate_once, unload_model
- [x] 3.2 Create `v_imagen_generator/cli.py` — argparse thin CLI, `v-imagen-generator generate` entry point
- [x] 3.3 Create `requirements.txt` with pinned deps: diffusers>=0.30.0, torch, transformers, accelerate, Pillow, peft, safetensors

## Phase 4: Tests

- [x] 4.1 Create `tests/fake_pipeline.py` — FakePipeline simulating step callbacks for GPU-free tests
- [x] 4.2 Write unit tests: request validation, config merge + CLI overrides, model resolution precedence, seed handling
- [x] 4.3 Write unit tests: PipelineKey cache hit/miss, scheduler key comparison, LoRA unload+reload tracking
- [x] 4.4 Write unit tests: CancellationToken mid-generation stop (token tests), output dir creation, PNG+JSON metadata write
- [x] 4.5 Write integration tests: event stream lifecycle (queued → progress → completed) with FakePipeline
- [x] 4.6 Write integration tests: pipeline reuse across consecutive generations (cache hit timing)
