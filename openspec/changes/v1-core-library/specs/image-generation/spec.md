# Spec: image-generation

> Async text-to-image generation with progress events, pipeline cache, scheduler/LoRA hot-swap, VRAM optimization.

## Requirements

### R1 — Async Event Streaming
The system MUST yield typed dataclass events via `async for` during generation: `queued`, `loading_model`, `model_loaded`, `loading_lora`, `warming_up`, `generating`, `progress`, `saving`, `completed`, `error`, `cancelled`.

- **GIVEN** a valid `GenerateRequest`,
  **WHEN** `generator.generate(request)` is called,
  **THEN** a `queued` event SHALL be emitted first, followed by lifecycle events up to `completed` or `error`.

- **GIVEN** a `progress` event,
  **WHEN** `event.percent` is inspected,
  **THEN** it SHALL be a float in `[0.0, 100.0]` and SHALL increase monotonically.

### R2 — Pipeline Cache
The system SHALL cache one pipeline at a time and reuse it when the same model is requested consecutively.

- **GIVEN** a previously loaded pipeline for model X,
  **WHEN** a second request for model X arrives,
  **THEN** the cached pipeline SHALL be returned without a second load.

- **GIVEN** a cached pipeline for model X,
  **WHEN** a request for model Y arrives,
  **THEN** the cache SHALL be evicted and a new pipeline loaded.

### R3 — Scheduler Hot-Swap
The system MUST change the scheduler in-place on the loaded pipeline without reloading the model.

- **GIVEN** a loaded pipeline with scheduler S1,
  **WHEN** `scheduler="euler_a"` is specified in the request,
  **THEN** `pipeline.scheduler` SHALL be replaced via `from_config()` and the model weights SHALL NOT be reloaded.

### R4 — LoRA Hot-Swap
The system MUST apply up to 2 LoRA adapters on the loaded pipeline and MUST call `unload_lora_weights()` before loading new ones.

- **GIVEN** a loaded pipeline with LoRA adapters A and B,
  **WHEN** a new request with LoRA adapters C and D arrives,
  **THEN** the system SHALL call `pipeline.unload_lora_weights()`, load C and D, and call `pipeline.set_adapters()` without reloading the model.

- **GIVEN** a request with an empty LoRA list,
  **WHEN** the previous request had loaded LoRAs,
  **THEN** the system SHALL call `pipeline.unload_lora_weights()` to clear adapters.

### R5 — VRAM Profiles
The system SHALL support three VRAM profiles: `fast`, `balanced`, and `low`.

| Profile | fp16 | Attention Slicing | VAE Slicing | Model CPU Offload |
|---------|------|-------------------|-------------|-------------------|
| fast    | YES  | NO                | NO          | NO                |
| balanced| YES  | YES               | YES         | NO                |
| low     | YES  | YES               | YES         | YES               |

- **GIVEN** a profile of `fast`,
  **WHEN** the pipeline is prepared,
  **THEN** only fp16 conversion SHALL be applied.

- **GIVEN** a profile of `balanced`,
  **WHEN** the pipeline is prepared,
  **THEN** `enable_attention_slicing()` and `enable_vae_slicing()` SHALL be called.

- **GIVEN** a profile of `low`,
  **WHEN** the pipeline is prepared,
  **THEN** `enable_model_cpu_offload()` SHALL additionally be called.

### R6 — Cancellation
The system MUST accept a `CancellationToken` and stop generation mid-step when `cancelled` is set to `True`.

- **GIVEN** a running generation with a `CancellationToken`,
  **WHEN** `token.cancelled = True` is set from another coroutine,
  **THEN** the generation SHALL stop at the next step boundary and a `cancelled` event SHALL be emitted.

### R7 — Model Resolution
The system SHALL resolve model path by precedence: `request.model_path` > `request.model` (lookup in settings) > `settings.default_model`.

- **GIVEN** a request with `model_path` set,
  **WHEN** generating,
  **THEN** `model_path` SHALL be used directly regardless of `model` or `default_model`.

- **GIVEN** `request.model` matches a key in `settings.models`,
  **WHEN** generating,
  **THEN** `settings.models[request.model].path` SHALL be used.

- **GIVEN** neither `model_path` nor `model` are set,
  **WHEN** generating,
  **THEN** `settings.default_model` SHALL be used as fallback.
