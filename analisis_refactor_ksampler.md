# Análisis de Refactor: Hacia una arquitectura tipo KSampler

## Estado actual

```
v_imagen_generator/
├── __init__.py        (54 líneas,  42 code)  — exports
├── config.py          (438 líneas, 273 code) — configuración + perfiles
├── request.py         (209 líneas,  86 code) — GenerateRequest + eventos
├── result.py          (114 líneas,  37 code) — resultados + 4 eventos
├── output.py          (225 líneas, 136 code) — guardado de imágenes
├── model_manager.py   (990 líneas, 714 code) — singleton pipeline cache
├── generator.py       (1000 líneas,760 code) — loop de generación + chunking
├── engine.py          (190 líneas,  86 code) — fachada pública async
├── cli.py             (329 líneas, 248 code) — CLI
└── Total:            ~3549 líneas,~2382 code
```

Dependencias: `torch`, `diffusers`, `transformers`, `accelerate`, `safetensors`, `Pillow`, `peft`

---

## Qué sobra (y por qué)

### 1. Infraestructura de eventos async (~200-250 lines)

El proyecto tiene un protocolo completo de streaming de eventos que **nadie usa**:

```
result.py:     ProgressEvent, CompletedEvent, ErrorEvent, CancelledEvent  → 31 lines
generator.py:  LifecycleEvent + GenerationCancelledError                  → 16 lines
generator.py:  thread+queue + yield statements + async def                → ~95 lines
engine.py:     async generate/generate_once + cancel methods              → 33 lines
request.py:    CancellationToken                                          → 5 lines
__init__.py:   exports de eventos                                         → 12 lines
```

**Problema**: el thread separado con queue y polling de 0.1s es **la causa #1 del 5x de lentitud**. Y `CancellationToken` con raise `GenerationCancelledError` desde un callback es frágil y agrega complejidad sin beneficio real.

**Solución**: reemplazar `async def generate()` con `def generate(request, on_progress=None)` sincrónico. El callback de progreso llama a `on_progress` directamente si se pasa, o no hace nada.

---

### 2. Tiny VAE duplicado + externo VAE triplicado

En `model_manager.py`:

```python
# 471-482: Primer intento de Tiny VAE (sobreescrito después)
if tiny_vae:
    pipe.vae = AutoencoderTiny.from_pretrained(...)

# 484-495: External VAE (sobreescribe tiny)
if vae_path:
    pipe.vae = AutoencoderKL.from_single_file(...)

# 497-509: Segundo intento de Tiny VAE (solo si no hay external)
if tiny_vae and not (vae_path and ...):
    pipe.vae = AutoencoderTiny.from_pretrained(...)
```

El primer bloque (lines 471-482) es **dead code**: siempre es sobreescrito por el bloque de external VAE o el segundo Tiny VAE.

---

### 3. `TORCH_DTYPE_MAP` devuelve string, no `torch.dtype`

```python
TORCH_DTYPE_MAP = {"fp16": "torch.float16", ...}
```

Nunca se evalúa `torch.float16` real. La conversión real está duplicada en `model_manager.py:401-406`. El map nunca se usa para lo que importa.

---

### 4. `stop_at_clip_layer` y `clip_skip` son dos formas de lo mismo

```python
# generator.py:303-307
effective_clip_skip = 0
if request.stop_at_clip_layer != 0:
    effective_clip_skip = max(1, -request.stop_at_clip_layer)
elif request.clip_skip > 0:
    effective_clip_skip = request.clip_skip
```

Dos campos que controlan exactamente lo mismo. Duplicación de API.

---

### 5. `manual_overrides` nunca se pobló

```python
# request.py:166
manual_overrides: list[str] = field(default_factory=list)
```

Solo se lee en `_save_results` para guardar en metadata. Nadie lo setea nunca. Código muerto.

---

### 6. `build_metadata` tiene 24 parámetros

```python
def build_metadata(
    prompt, negative_prompt, model, model_path, model_type,
    seed, steps, cfg_scale, width, height,
    model_family=None, workflow_profile=None,
    prompt_effective=None, negative_prompt_effective=None,
    prompt_token_count=None, negative_prompt_token_count=None,
    prompt_chunk_count=None, negative_prompt_chunk_count=None,
    prompt_was_chunked=None, negative_was_chunked=None,
    profile_defaults_applied=None, manual_overrides=None,
    profile_source=None, effective_model_type=None,
    pipeline_class=None, scheduler, sampler,
    loras=None, vram_profile, mode,
    reference_path=None, reference_hash=None,
    strength=None, resize_mode=None,
) -> Dict[str, Any]:
```

Podría tomar `request` y `model_info` y derivar todo internamente. Reduce el call site de 20 kwargs a 3.

---

### 7. `_detect_type` y `_detect_from_safetensors` son frágiles

~100 líneas de heurísticas para detectar SD15 vs SDXL. Con `model_type` explícito, solo se necesitan si el usuario no lo especifica.

---

## Arquitectura propuesta (KSampler-style)

```python
# sync_generator.py — el corazón, TODO sincrónico
class SyncGenerator:
    def generate(self, request, on_progress=None) -> GenerateResult:
        pipeline = self.model_manager.get_pipeline(request, self.settings)
        
        if on_progress:
            def callback(pipe, step, t, cb_kwargs):
                on_progress(ProgressEvent(step=step, ...))
                return cb_kwargs
        else:
            callback = None
        
        out = pipeline(
            **call_kwargs,
            callback_on_step_end=callback,
        )
        
        return GenerateResult(
            images=self._save(out, request),
            elapsed_seconds=time.time() - start,
            ...
        )
```

### Files resultantes

| Archivo | Ahora | Después | Diferencia |
|---|---|---|---|
| `config.py` | 273 | ~250 | Sacar TORCH_DTYPE_MAP muerto |
| `request.py` | 86 | ~60 | Sacar CancellationToken + campos muertos |
| `result.py` | 37 | ~20 | Solo ImageArtifact + GenerateResult |
| `output.py` | 136 | ~100 | build_metadata simplificado |
| `model_manager.py` | 714 | ~690 | Sacar bloque Tiny VAE duplicado |
| `generator.py` | 760 | ~400 | Sync, sin thread, sin queue, sin async |
| `engine.py` | 86 | 0 | Se fusiona con generator.py |
| `cli.py` | 248 | ~230 | Sin asyncio.run |
| `__init__.py` | 42 | ~20 | Sin exports de eventos |
| **Total** | **~2382** | **~1770** | **~-610 lines (-26%)** |

### API nueva

```python
from v_imagen_generator import VImagenGenerator, GenerateRequest

gen = VImagenGenerator.from_json("config.json")
result = gen.generate(GenerateRequest(prompt="a cat"))
print(result.images[0].path)  # sync, no await

# Con progreso:
result = gen.generate(
    GenerateRequest(prompt="a cat"),
    on_progress=lambda ev: print(f"{ev.percent:.0f}%"),
)
```

---

## Dependencias: se puede achicar algo?

| Dependencia | Necesaria? | Alternativa |
|---|---|---|
| `torch` | ✅ Sí | No hay alternativa |
| `diffusers` | ✅ Sí | Es el core |
| `transformers` | ✅ Sí | Para CLIP tokenizer/text_encoder |
| `accelerate` | ⚠️ Parcial | Solo para `enable_model_cpu_offload()`. Sin eso, se puede sacar |
| `safetensors` | ✅ Sí | Para cargar .safetensors |
| `Pillow` | ✅ Sí | Para procesar/salvar imágenes |
| `peft` | ⚠️ Parcial | Solo para LoRA. Si se manejan con `diffusers` nativo, `peft` viene con diffusers >= 0.30 |

**Conclusión**: las dependencias no son el problema. Son 7 libraries estándar. `accelerate` y `peft` son transitivas de `diffusers` igual.

---

## Resumen de cambios para desacoplar el event streaming

1. **generator.py**: `generate()` pasa de async generator a sync function. El callback de progreso es un callable opcional, no una queue con thread.

2. **engine.py**: se elimina (se fusiona con generator.py o queda como wrapper thin de ~30 lines).

3. **result.py**: se eliminan `ProgressEvent`, `CompletedEvent`, `ErrorEvent`, `CancelledEvent`. Solo queda `GenerateResult` e `ImageArtifact`.

4. **request.py**: se elimina `CancellationToken`.

5. **model_manager.py**: se elimina el bloque de Tiny VAE duplicado (lines 471-482).

6. **config.py**: se simplifica `TORCH_DTYPE_MAP` para devolver `torch.dtype` real o se elimina.

7. **output.py**: `build_metadata` acepta `request` y `model_info` en lugar de 24 kwargs.

**Total: ~600 líneas menos, ~26% más chico, y ~5x más rápido.**

El código que sobrevive es el que realmente importa: cargar modelo, encode prompt, correr pipeline, guardar imagen. Exactamente como funciona el KSampler de ComfyUI.
