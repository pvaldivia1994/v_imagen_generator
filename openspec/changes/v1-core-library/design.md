# Design: v1 — v_imagen_generator Core Library

## Technical Approach

Flat 8-file package at `v_imagen_generator/`. Async generator yields typed dataclass events. Singleton `ModelManager` caches one pipeline; scheduler and LoRA swap in-place. Config merges JSON + CLI via `dict.update()`. VRAM profiles map to Diffusers flags. No GPU needed for tests via `FakePipeline`.

## Architecture Decisions

### 1. Flat 8-File Layout (Phase Refactor Later)

| Option | Tradeoff | Decision |
|--------|----------|----------|
| 20-module destino (per plan_v1.md) | Correct abstraction, high up-front overhead | ❌ Rejected |
| Flat 8 files, same public API | Less filesystem overhead, same stable API from day one | ✅ **Chosen** |

Public API in `__init__.py` stays stable; refactoring to modules (phase 4) is a mechanical move.

### 2. Async Generator over Callbacks

| Option | Tradeoff | Decision |
|--------|----------|----------|
| Callback `on_step(progress)` | Tight coupling, hard to adapt to WS/HTTP/UI | ❌ Rejected |
| `async for event in gen.generate(req)` | Decoupled consumer, any frontend can consume events | ✅ **Chosen** |

One pattern for CLI, FastAPI, WebSocket, or GUI — no redesign per consumer.

### 3. Pipeline Cache with In-Place Hot-Swap

Full pipeline reload only on model/path/precision/vram_profile change. Scheduler swapped via `pipeline.scheduler = SchedulerClass.from_config(...)`. LoRA cleaned via `unload_lora_weights()` + `load_lora_weights()` + `set_adapters()`. This avoids the ~3-10s reload penalty.

### 4. Shared CancellationToken Over asyncio Cancellation

| Option | Tradeoff | Decision |
|--------|----------|----------|
| `asyncio.Task.cancel()` | Unwinds the stack, can't emit final cancelled event | ❌ Rejected |
| Shared `CancellationToken.cancelled: bool` checked per step callback | Cooperative, clean event emission, caller controls when | ✅ **Chosen** |

## Data Flow

```
GenerateRequest ──→ VImagenGenerator.generate()
                        │
                        ▼
                   DiffusionGenerator
                        │
              ┌─────────┼──────────┐
              ▼         ▼          ▼
        ModelManager  Scheduler  LoraManager
              │         │          │
              └─────────┴──────────┘
                        │
              pipeline.__call__(callback_on_step_end)
                        │
              ┌─────────┼──────────┐
              ▼         ▼          ▼
         CancellationToken  VramOptimizer  OutputManager
         (checked each                  (PNG + JSON)
          step boundary)                    │
                                            ▼
                                     GenerateResult
```

Events: `queued → loading_model → model_loaded → loading_lora → warming_up → progress(N%) → saving → completed | error | cancelled`.

## File Changes

| File | Action | Description |
|------|--------|-------------|
| `v_imagen_generator/__init__.py` | Create | Public API exports: VImagenGenerator, GenerateRequest, events, result types |
| `v_imagen_generator/engine.py` | Create | VImagenGenerator class — `from_json()`, `generate()`, `generate_once()`, `unload_model()` |
| `v_imagen_generator/request.py` | Create | GenerateRequest, LoraRequest, CancellationToken dataclasses with validation |
| `v_imagen_generator/result.py` | Create | GenerateResult, ImageArtifact, all event dataclasses (ProgressEvent, CompletedEvent, etc.) |
| `v_imagen_generator/config.py` | Create | Settings dataclass, ConfigLoader.load() with JSON + CLI merge, model_defaults per type |
| `v_imagen_generator/model_manager.py` | Create | Singleton ModelManager, PipelineKey, pipeline cache, scheduler/LoRA hot-swap, model resolution |
| `v_imagen_generator/generator.py` | Create | DiffusionGenerator — main generation loop, VRAM profile application, step callback bridge |
| `v_imagen_generator/output.py` | Create | OutputManager — directory creation, PNG metadata (PngInfo tEXt), JSON sidecar, naming |
| `v_imagen_generator/cli.py` | Create | `argparse` CLI, `v-imagen-generator generate` entry point |

## Interfaces / Contracts

Full dataclass definitions in `plan_v1.md` (§Request, §Result, §Eventos). Key contracts:

```python
# VImagenGenerator — public API (engine.py)
class VImagenGenerator:
    @classmethod def from_json(cls, path: str) -> VImagenGenerator
    async def generate(self, req: GenerateRequest) -> AsyncIterator[BaseEvent]
    async def generate_once(self, req, on_progress=None) -> GenerateResult
    async def unload_model(self)

# ModelManager — pipeline lifecycle (model_manager.py)
class ModelManager:
    async def get_pipeline(self, req, ctx) -> DiffusionPipeline
    async def apply_scheduler(self, pipeline, name: str)
    async def apply_loras(self, pipeline, loras: list[LoraRequest])
    async def unload_current(self)
```

Model precedence: `request.model_path` → `settings.models[key].path` → `settings.default_model`.

## Testing Strategy

| Layer | What | How |
|-------|------|-----|
| Unit | Request validation, config merge, model resolution, output dir creation | Pure Python, no GPU |
| Unit | Pipeline cache hit/miss, scheduler key comparison | Mock ModelManager |
| Unit | CancellationToken stops mid-generation | FakePipeline in DiffusionGenerator |
| Integration | Event stream: queued → progress → completed | FakePipeline simulates step callbacks |
| Integration | LoRA unload+reload without pipeline reload | FakePipeline tracks `unload_lora_weights()` |

`FakePipeline.__call__` iterates `range(steps)` calling `callback_on_step_end(...)` per step, returns a fake PIL result. All integration tests run without GPU.

## Open Questions

- [ ] Python version constraint — target 3.11+ for `str | None` syntax?
