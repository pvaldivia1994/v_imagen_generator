# `v_imagen_generator` — Plan v1

> Librería Python reutilizable para generación de imágenes con Diffusers.
> Una CLI puede existir, pero es solo una capa encima del motor principal.

---

## Estrategia de implementación

**v1 compacta funcional → luego refactorizar cuando duela**, no al revés.

El plan grande (20 módulos) es la **arquitectura destino**. Para v1 se arranca con ~8 archivos manteniendo la API pública final estable desde el día uno.

### v1 — Compacta (7-8 archivos)

```
v_imagen_generator/
├── __init__.py       # API pública
├── engine.py         # VImagenGenerator
├── request.py        # GenerateRequest, LoraRequest, CancellationToken
├── result.py         # GenerateResult, ImageArtifact, Eventos
├── config.py         # Settings + ConfigLoader
├── model_manager.py  # Carga/cache/unload/model detection básico
├── generator.py      # DiffusionGenerator
├── output.py         # Guardar imagen + metadata PNG/JSON
└── cli.py            # CLI opcional (fuera del package si prefieres)
```

### Arquitectura destino (post-refactor)

```
v_imagen_generator/
├── __init__.py
├── core/             # engine, request, result, events
├── config/           # settings, loader, defaults
├── models/           # model_manager, model_detector, pipeline_factory
├── generation/       # generator, schedulers, callbacks
├── optimization/     # vram_profiles, torch_config, offload
├── lora/             # lora_manager, lora_registry
├── metadata/         # png_metadata, manifest
├── storage/          # output_manager, file_naming
├── cli/              # main, repl
└── testing/          # fake_pipeline, fixtures
```

### Fases contra módulos

| Fase | Archivos nuevos | Módulos destino |
|------|----------------|-----------------|
| v1 | engine, request, result, config, model_manager, generator, output, cli | `core/`, `config/` |
| v2 (VRAM) | vram_profiles, offload | `optimization/` |
| v3 (expansión) | model_detector, pipeline_factory, lora_manager | `models/`, `lora/`, `generation/` |

---

## Filosofía

```python
from v_imagen_generator import VImagenGenerator, GenerateRequest

generator = VImagenGenerator.from_json("config.json")

request = GenerateRequest(
    prompt="pixel art knight, dark fantasy, 64x64 sprite",
    negative_prompt="blurry, bad anatomy, low quality",
    width=512,
    height=512,
    steps=25,
    cfg_scale=7.0,
    seed=1234,
    scheduler="dpmpp_2m",
    model="dreamshaper-xl",
)

result = await generator.generate_once(request)
print(result.images[0].path)
```

Y para feedback de progreso:

```python
async for event in generator.generate(request):
    print(event.percent, event.message)
```

---

## Estructura de carpetas

```
v_imagen_generator/
│
├── __init__.py
│
├── core/
│   ├── engine.py              # VImagenGenerator: API pública principal
│   ├── request.py             # GenerateRequest, LoraRequest, ImageSize...
│   ├── result.py              # GenerateResult, ImageArtifact
│   ├── events.py              # ProgressEvent, CompletedEvent, ErrorEvent...
│   ├── exceptions.py
│   └── types.py
│
├── config/
│   ├── settings.py            # ImagenGeneratorSettings
│   ├── loader.py              # Carga JSON/env/config
│   └── defaults.py
│
├── models/
│   ├── model_manager.py       # Cache singleton de pipelines
│   ├── model_detector.py      # Detecta SD15, SDXL, SD3, FLUX...
│   ├── model_registry.py      # Registro de modelos conocidos
│   └── pipeline_factory.py    # Crea pipelines diffusers
│
├── generation/
│   ├── generator.py           # Lógica principal de generación
│   ├── schedulers.py          # Euler, Euler A, DPM++ 2M, UniPC...
│   ├── callbacks.py           # Bridge de progreso
│   ├── seeds.py               # Manejo de seeds
│   └── safety.py              # Opcional
│
├── optimization/
│   ├── vram_profiles.py       # fast, balanced, low, extreme
│   ├── torch_config.py
│   ├── offload.py
│   └── memory.py
│
├── lora/
│   ├── lora_manager.py
│   ├── lora_registry.py
│   └── lora_types.py
│
├── metadata/
│   ├── png_metadata.py
│   └── manifest.py
│
├── storage/
│   ├── output_manager.py
│   ├── file_naming.py
│   └── cache_paths.py
│
├── cli/
│   ├── main.py
│   └── repl.py
│
└── testing/
    ├── fake_pipeline.py
    └── fixtures.py
```

---

## API pública

En `v_imagen_generator/__init__.py`:

```python
from v_imagen_generator.core.engine import VImagenGenerator
from v_imagen_generator.core.request import GenerateRequest, LoraRequest
from v_imagen_generator.core.result import GenerateResult, ImageArtifact
from v_imagen_generator.core.events import (
    ProgressEvent,
    CompletedEvent,
    ErrorEvent,
    CancelledEvent,
)
```

---

## Clase principal: `VImagenGenerator`

```python
class VImagenGenerator:
    def __init__(self, settings: ImagenGeneratorSettings):
        self.settings = settings
        self.model_manager = ModelManager(settings)
        self.generator = DiffusionGenerator(
            settings=settings,
            model_manager=self.model_manager,
        )

    @classmethod
    def from_json(cls, path: str) -> "VImagenGenerator":
        settings = ConfigLoader.load(path)
        return cls(settings)

    async def generate(self, request: GenerateRequest):
        async for event in self.generator.generate(request):
            yield event

    async def generate_once(
        self, request: GenerateRequest, on_progress=None
    ):
        final_result = None

        async for event in self.generate(request):
            if event.type == "progress" and on_progress:
                on_progress(event)
            if event.type == "completed":
                final_result = event.result

        if final_result is None:
            raise GenerationError("La generación no produjo resultado.")

        return final_result

    async def unload_model(self):
        await self.model_manager.unload_current()

    def get_model_info(self):
        return self.model_manager.get_current_info()
```

---

## Request principal

```python
@dataclass
class CancellationToken:
    """Token compartido para cancelar generación en ejecución.
    Pasás la misma instancia a GenerateRequest, y desde otro lado
    setteás token.cancelled = True para interrumpir."""
    cancelled: bool = False


@dataclass
class GenerateRequest:
    prompt: str
    negative_prompt: str | None = None
    model: str | None = None          # Nombre lógico (clave en settings.models)
    model_path: str | None = None     # Ruta directa (tiene prioridad sobre model)
    width: int = 512
    height: int = 512
    steps: int = 25
    cfg_scale: float = 7.0
    seed: int | None = None
    scheduler: str = "euler"
    batch_size: int = 1
    loras: list[LoraRequest] = field(default_factory=list)
    output_dir: str | None = None
    filename_prefix: str = "image"
    vram_profile: str = "balanced"
    save_metadata: bool = True
    return_pil: bool = False           # Default False — usar con cuidado en RTX 3050
    cancellation_token: CancellationToken | None = None


@dataclass
class LoraRequest:
    path: str
    weight: float = 1.0
    adapter_name: str | None = None


### Validaciones de request

- `batch_size > 1` + SDXL 1024x1024 → warning/error si perfil no es `fast`
- `batch_size > 1` + FLUX → warning/error directo
- prompt vacío → error
- `return_pil=True` → memory advisory en RTX 3050
```

---

## Resultado

```python
@dataclass
class ImageArtifact:
    path: str
    seed: int
    width: int
    height: int
    metadata: dict[str, Any]


@dataclass
class GenerateResult:
    images: list[ImageArtifact]
    request: GenerateRequest
    model_info: dict[str, Any]
    elapsed_seconds: float
```

---

## Eventos de progreso

```python
@dataclass
class ProgressEvent:
    type: Literal["progress"] = "progress"
    step: int = 0
    total_steps: int = 0
    percent: float = 0.0
    message: str = ""
```

Tipos de evento: `queued`, `loading_model`, `model_loaded`, `loading_lora`, `warming_up`, `generating`, `progress`, `saving`, `completed`, `error`, `cancelled`.

```python
async for event in generator.generate(request):
    if event.type == "progress":
        print(f"{event.percent}% - {event.message}")
    elif event.type == "completed":
        print("Imagen generada:", event.result.images[0].path)
```

---

## Flujo interno de generación

```
VImagenGenerator.generate(request)
│
├── validar request (prompt, batch_size, resolución según modelo)
├── resolver configuración final (model_defaults + request)
├── resolver modelo (precedencia: model_path > model > settings.default_model)
├── obtener pipeline del ModelManager
│   ├── si mismo modelo → reutilizar pipeline
│   ├── si mismo modelo, mismo scheduler → reutilizar
│   ├── si mismo modelo, scheduler diferente → cambiar scheduler en vivo
│   ├── si mismo modelo, LoRAs diferentes → unload_lora_weights + reload adapters
│   └── si modelo diferente → descargar y recargar pipeline
│
├── verificar CancellationToken
├── preparar seed
├── emitir evento warming_up
├── aplicar optimización VRAM
├── aplicar LoRAs (si no se hizo arriba)
├── ejecutar pipeline Diffusers con callback por step
│   ├── en cada step: verificar CancellationToken
│   ├── emitir evento progress con step/total
│   └── si token.cancelled → raise GenerationCancelled → emitir CancelledEvent
│
├── guardar imagen con metadata PNG
├── escribir metadata JSON lateral
├── emitir evento completed con GenerateResult
└── cleanup de memoria
```

---

## ModelManager

```python
class ModelManager:
    _instance = None

    def __init__(self, settings):
        self.settings = settings
        self.current_key = None
        self.pipeline = None

    async def get_pipeline(self, request: GenerateRequest):
        key = PipelineKey.from_request(request)

        if self.pipeline is not None and self.current_key == key:
            return self.pipeline

        await self.unload_current()
        self.pipeline = await self.load_pipeline(key)
        self.current_key = key
        return self.pipeline

    async def unload_current(self):
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        self.current_key = None
        clear_cuda_memory()
```

`PipelineKey` incluye: `model_path`, `model_type`, `precision`, `vram_profile`, `tiny_vae`.

> **⚠️ Importante**: el scheduler y los LoRAs **NO** deben forzar una recarga completa del pipeline. Se pueden cambiar sobre el pipeline ya cargado:
>
> - **Scheduler**: `pipeline.scheduler = SchedulerClass.from_config(pipeline.scheduler.config)` — sin recargar el modelo
> - **LoRAs**: `pipeline.unload_lora_weights()` + `pipeline.load_lora_weights(...)` + `set_adapters(...)` — sin recargar el modelo
>
> Recargar el pipeline entero solo cuando cambia: `model_path`, `model_type`, `precision`, `vram_profile`, o `tiny_vae`.

> **Lección de vtool_comfyui**: también resolver `default_model` — si `model_path` apunta a un directorio y `default_model` está definido, resolver como `model_path/default_model.safetensors`. Esto permite configs que apuntan a un directorio de checkpoints sin rutas absolutas por modelo.

### Precedencia de resolución de modelo

```
1. request.model_path si viene (ruta directa)
2. request.model si viene y existe en settings.models[request.model].path
3. settings.default_model — resuelve como settings.models_directory + default_model
```

Si `model_path` apunta a un directorio diffusers → `from_pretrained()`
Si apunta a `.safetensors`/`.ckpt` → `from_single_file()`

---

## Detección de modelo

```python
class ModelDetector:
    def detect(self, path: str) -> ModelInfo:
        if self._is_diffusers_directory(path):
            return self._detect_from_diffusers_dir(path)
        if path.endswith((".safetensors", ".ckpt")):
            return self._detect_from_single_file(path)
        raise UnsupportedModelError(path)
```

Tipos: `sd15`, `sd21`, `sdxl`, `sd3`, `flux`

---

## PipelineFactory

```python
class PipelineFactory:
    def create(self, model_info: ModelInfo, settings: RuntimeSettings):
        if model_info.type == "sd15":
            return self._create_sd15(model_info, settings)
        if model_info.type == "sdxl":
            return self._create_sdxl(model_info, settings)
        if model_info.type == "sd3":
            return self._create_sd3(model_info, settings)
        if model_info.type == "flux":
            return self._create_flux(model_info, settings)
        raise UnsupportedModelError(model_info.type)
```

> **Lección de vtool_comfyui**: siempre deshabilitar el `safety_checker` al cargar (`safety_checker=None`). Para single-file loading, usar `from_single_file()` en lugar de `from_pretrained()`.

---

## Perfiles VRAM

| Perfil     | fp16 | Attention Slicing | VAE Slicing | VAE Tiling | Model CPU Offload | Sequential Offload | Tiny VAE |
|------------|------|-------------------|-------------|------------|-------------------|--------------------|----------|
| `fast`     | ✅   | ❌                | ❌          | ❌         | ❌                | ❌                 | ❌       |
| `balanced` | ✅   | ✅                | ✅          | ❌         | ❌                | ❌                 | ❌       |
| `low`      | ✅   | ✅                | ✅          | ✅         | ✅                | ❌                 | ❌       |
| `extreme`  | ✅   | ✅                | ✅          | ✅         | ✅                | ✅                 | ✅       |

---

## SchedulerFactory

```python
class SchedulerFactory:
    def apply(self, pipeline, scheduler_name: str):
        scheduler_cls = self.get_scheduler_class(scheduler_name)
        pipeline.scheduler = scheduler_cls.from_config(
            pipeline.scheduler.config
        )
        return pipeline
```

Schedulers iniciales: `euler`, `euler_a`, `dpmpp_2m`, `unipc`, `ddim`

> **⚠️ FLUX**: usa `FlowMatchEulerDiscreteScheduler` por defecto. NO se debe cambiar. El `SchedulerFactory` debe detectar el tipo de modelo y omitir el cambio para FLUX.

---

## LoRAManager

```python
class LoraManager:
    def apply_loras(self, pipeline, loras: list[LoraRequest]):
        if not loras:
            return pipeline

        # Importante: limpiar adapters previos para evitar acumulación
        pipeline.unload_lora_weights()

        adapter_names = []
        for index, lora in enumerate(loras):
            adapter_name = lora.adapter_name or f"lora_{index}"
            pipeline.load_lora_weights(lora.path, adapter_name=adapter_name)
            adapter_names.append(adapter_name)

        weights = [lora.weight for lora in loras]
        pipeline.set_adapters(adapter_names, adapter_weights=weights)
        return pipeline
```

> **⚠️ Siempre llamar `unload_lora_weights()` antes de cargar nuevos LoRAs.** Diffusers acumula adapters si no se limpian, lo que puede causar mezclas inesperadas y consumir más VRAM.

Límite configurable: `max_loras` en settings.

---

## Configuración JSON

```json
{
  "models_directory": "C:/AI/models/image",
  "output_directory": "C:/AI/outputs/images",
  "default_model": "dreamshaper-xl",

  "default_scheduler": "dpmpp_2m",
  "device": "cuda",
  "torch_dtype": "fp16",
  "vram_profile": "balanced",
  "max_loras": 2,
  "save_metadata": true,
  "auto_create_output_dir": true,

  "models": {
    "dreamshaper-xl": {
      "path": "C:/AI/models/image/dreamshaperXL.safetensors",
      "type": "sdxl"
    },
    "flux-schnell": {
      "path": "C:/AI/models/image/flux-schnell",
      "type": "flux"
    }
  },

  "model_defaults": {
    "sdxl": {
      "width": 1024,
      "height": 1024,
      "steps": 25,
      "cfg_scale": 7.0
    },
    "flux": {
      "width": 1024,
      "height": 1024,
      "steps": 4,
      "cfg_scale": 0.0
    },
    "sd15": {
      "width": 512,
      "height": 512,
      "steps": 25,
      "cfg_scale": 7.5
    }
  }
}
```

### Mapeo de `torch_dtype`

| Config value | torch.dtype |
|-------------|-------------|
| `"fp16"` | `torch.float16` |
| `"bf16"` | `torch.bfloat16` |
| `"fp32"` | `torch.float32` |

En Windows + RTX 3050 → `fp16` por defecto.

---

## Metadata

Cada imagen guarda metadata embebida en PNG + un `.json` lateral.

```text
image_0001.png
image_0001.json
```

```json
{
  "prompt": "pixel art knight, dark fantasy",
  "negative_prompt": "blurry, bad anatomy",
  "model": "dreamshaper-xl",
  "model_path": "C:/AI/models/image/dreamshaperXL.safetensors",
  "model_type": "sdxl",
  "seed": 1234,
  "steps": 25,
  "cfg_scale": 7.0,
  "scheduler": "dpmpp_2m",
  "width": 512,
  "height": 512,
  "loras": [
    {
      "path": "C:/AI/loras/pixel-art.safetensors",
      "weight": 0.8
    }
  ],
  "created_at": "2026-06-14T12:00:00"
}
```

---

## CLI (opcional)

```bash
v-imagen-generator generate ^
  --model dreamshaper-xl ^
  --prompt "pixel art witch, 64x64 sprite" ^
  --steps 25 ^
  --width 512 ^
  --height 512
```

```bash
v-imagen-generator repl
```

La CLI es una capa fina:

```python
generator = VImagenGenerator.from_json(config_path)
async for event in generator.generate(request):
    render_event_in_console(event)
```

---

## Testing sin GPU

```python
class FakePipeline:
    def __call__(self, *args, **kwargs):
        callback = kwargs.get("callback_on_step_end")
        steps = kwargs.get("num_inference_steps", 5)
        for step in range(steps):
            if callback:
                callback(self, step, None, {})
        return FakePipelineResult()
```

Tests planeados:

**Unidad (sin GPU):**
- Carga config JSON + CLI overrides
- Request validation (prompt vacío, batch_size+SDXL, batch_size+FLUX)
- Seed fijo
- Pipeline cache hit/miss
- Scheduler hot-swap (sin recargar modelo)
- LoRA unload + reload (sin recargar modelo)
- Cancelación con CancellationToken
- Output manager crea carpetas
- Metadata PNG/JSON se escribe correctamente
- Model defaults por tipo
- Precedencia de resolución de modelo (model_path > model > default)

**Integración (con FakePipeline):**
- Generate emite eventos: queued → progress 0→100 → completed
- CancellationToken corta la generación y emite CancelledEvent
- Reutilización de pipeline en generaciones consecutivas

---

## Fases de desarrollo

### Fase 1 — v1 Compacta (ahora)
API pública estable, SD15 + SDXL desde single-file y diffusers directory, un pipeline en caché, scheduler hot-swap, LoRA (1-2), eventos async + CancellationToken, perfiles VRAM basicos (fast/balanced/low), metadata PNG+JSON, tests con FakePipeline sin GPU, CLI generate simple.

Archivos: `engine.py`, `request.py`, `result.py`, `config.py`, `model_manager.py`, `generator.py`, `output.py`, `cli.py`

### Fase 2 — Optimización RTX 3050 (8 GB)
Perfiles VRAM refinados, attention slicing, VAE slicing/tiling, CPU offload, sequential offload, tiny VAE, limpieza de VRAM, `model_defaults` por tipo.

### Fase 3 — Expansión
LoRA múltiple (>2), FLUX estable, SD3, img2img, inpainting, ControlNet, cola de trabajos, WebSocket progress, preview parcial, REPL completo.

### Fase 4 — Refactor a módulos
Dividir archivos planos en módulos destino:
```
model_manager.py → models/
output.py        → storage/ + metadata/
generator.py     → generation/ + optimization/
config.py        → config/
```

---

## Resumen arquitectura

```
v_imagen_generator
│
├── VImagenGenerator
│   ├── generate()
│   ├── generate_once()
│   ├── unload_model()
│   └── get_model_info()
│
├── ModelManager
│   ├── ModelDetector
│   ├── PipelineFactory
│   └── Pipeline cache
│
├── DiffusionGenerator
│   ├── SchedulerFactory
│   ├── LoraManager
│   ├── VramOptimizer
│   └── ProgressBridge
│
├── OutputManager
│   ├── FileNaming
│   ├── PNG metadata
│   └── JSON manifest
│
└── CLI opcional
```

La decisión arquitectónica más importante:

```python
async for event in generator.generate(request):
    ...
```

En vez de solo:

```python
result = await generator.generate(request)
```

Porque con eventos podés usar la misma librería en consola, FastAPI, WebSocket, UI de escritorio, worker local o chat con IA sin rediseñar nada después.

---

## Referencia: `vtool_comfyui` (proyecto similar analizado)

Se analizó `C:\_Github\vtool_comfyui\app` como referencia — un generador funcional con diffusers para SD 1.5, SDXL, SD3 y FLUX, optimizado para RTX 3050 8GB.

### Arquitectura (4 archivos)

```
app/
├── config.py           # GenerationConfig dataclass + load_config() + parse_cli()
├── model_manager.py    # Singleton ModelManager, carga/descarga/caché + LoRA + VRAM
├── generator.py        # ImageGenerator — ejecuta pipeline, guarda imagen con metadata
├── main.py             # Entry point + CLI argparse + REPL interactivo
```

### Patrones útiles que incorporamos al plan

| Patrón | Lección |
|--------|---------|
| **Config merge** | `load_config(config_path, cli_overrides)` — JSON base + CLI override es más simple que parser separado |
| **Pipeline map** | Dict `{ "sd15": StableDiffusionPipeline, "sdxl": StableDiffusionXLPipeline, ... }` con import condicional para flux/sd3 |
| **Default model** | Si `model_path` es directorio + `default_model` existe → resolver como `dir/file.safetensors` |
| **Auto-detección** | Lee `model_index.json`, busca `"FluxPipeline"`, `"StableDiffusionXLPipeline"`, etc. Fallback: estructura de directorios |
| **Safety checker** | Siempre `safety_checker=None` en carga |
| **Single file** | `from_single_file()` para `.safetensors`/`.ckpt` (solo SD15/SDXL) |
| **FLUX scheduler** | No se debe cambiar — usa FlowMatchEuler por defecto |
| **Tiny VAE** | `AutoencoderTiny.from_pretrained("madebyollin/taesd")` — hay variante por tipo de modelo (`taesd`, `taesdxl`, `taef1`, `taesd3`) |
| **VRAM en práctica** | `enable_attention_slicing()` + `enable_vae_slicing()` + `enable_model_cpu_offload()` base; `enable_sequential_cpu_offload()` para low vram extremo |
| **Cache validation** | El test de generación corre 2 veces y verifica que la segunda sea más rápida (cache hit) |

### Testing (ya funcional en el proyecto de referencia)

Los tests están en `examples/test_generation.py` y cubren:

```
✔ test_defaults                  — valores por defecto de GenerationConfig
✔ test_config_from_json          — carga desde archivo JSON temporal
✔ test_config_cli_overrides_json — CLI pisa valores del JSON
✔ test_config_from_dict_filters_unknown_keys
✔ test_model_manager_singleton   — verifica que ModelManager() es singleton
✔ test_output_dir_creation       — crea directorios anidados automáticamente
✔ test_lora_config               — LoRA paths y weights
✔ run_generation                 — generación real con validación de caché
```

Todos los tests unitarios corren sin GPU ni modelo (dependencias Python solamente).

### Diferencias clave con este plan

| Aspecto | vtool_comfyui | v_imagen_generator (plan) |
|---------|---------------|--------------------------|
| API | Sincrónica (`gen.generate(cfg)`) | Asincrónica con eventos (`async for event`) |
| Estructura | 4 archivos planos | ~20 archivos organizados en módulos |
| LoRAs | Hasta 2, fijo | N ilimitado (configurable) |
| Perfiles VRAM | Flags booleanos | Enum con perfiles predefinidos |
| Metadata | Solo PNG embebida | PNG + JSON lateral |
| Output naming | Fijo (1 archivo) | OutputManager con naming automático |
| Público objetivo | Scripting / CLI directa | Librería reutilizable con CLI opcional |

### Riesgo detectado

**Over-engineering para v1**: el proyecto de referencia logra exactamente lo mismo en 4 archivos. Conviene empezar con una estructura más chica (ej. 6-8 archivos) y expandir a medida que haga falta, en lugar de arrancar con 20 módulos.
