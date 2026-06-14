# `v_imagen_generator` — Plan v2: img2img

> Generar imágenes a partir de una imagen de referencia + prompt.
> Sin descargas extra, funciona con cualquier checkpoint existente.

---

## ¿Qué es img2img?

En lugar de arrancar desde ruido puro (txt2img), img2img arranca desde **tu imagen + ruido controlado**. El parámetro `strength` define cuánto ruido se agrega antes de denoising:

```
strength = 0.0 → sin cambios (idéntica a la original)
strength = 0.3 → cambios sutiles (color, textura)
strength = 0.5 → cambios moderados (estilo diferente, composición similar)
strength = 0.7 → cambios fuertes (misma composición, estilo muy diferente)
strength = 1.0 → ruido total (equivalente a txt2img desde cero, no exactamente igual)
```

> ⚠️ `strength=1.0` pierde casi toda la influencia de la imagen inicial, pero en la práctica
> no se comporta exactamente igual que txt2img.

## Pipelines de Diffusers

| Modelo | txt2img | img2img |
|--------|---------|---------|
| SD 1.5 | `StableDiffusionPipeline` | `StableDiffusionImg2ImgPipeline` |
| SDXL | `StableDiffusionXLPipeline` | `StableDiffusionXLImg2ImgPipeline` |

Ambas img2img aceptan:
- `image: PIL.Image` — la imagen de referencia
- `strength: float` — 0.0 a 1.0
- `prompt`, `negative_prompt`, `num_inference_steps` — igual que txt2img

**No requiere modelos extra.** Usa el mismo UNet, VAE y text encoder.

## GenerationMode

En vez de `has_reference: bool`, usar un Enum que prepare la arquitectura para v3/v4:

```python
class GenerationMode(str, Enum):
    TEXT_TO_IMAGE = "text_to_image"
    IMAGE_TO_IMAGE = "image_to_image"
    INPAINT = "inpaint"       # futuro
    CONTROLNET = "controlnet" # plan v4
    IP_ADAPTER = "ip_adapter" # plan v3
```

El modo se auto-detecta si no se especifica:

```python
if request.mode is None:
    if request.reference_image:
        mode = GenerationMode.IMAGE_TO_IMAGE
    else:
        mode = GenerationMode.TEXT_TO_IMAGE
```

## Flujo de generación (img2img)

```
GenerateRequest con reference_image
│
├── mode auto-detect: reference_image presente → IMAGE_TO_IMAGE
│
├── ImageInputResolver:
│   ├── acepta str | Path | PIL.Image.Image
│   ├── valida que existe (si es archivo)
│   ├── abre con PIL
│   ├── corrige EXIF orientation
│   ├── convierte a RGB (sin canal alpha)
│   └── redimensiona según resize_mode
│
├── Pipeline: img2img en vez de txt2img
│   ├── SD 1.5 → StableDiffusionImg2ImgPipeline
│   └── SDXL → StableDiffusionXLImg2ImgPipeline
│
├── Pasamos image + strength al pipeline
├── Pipeline calcula steps internamente: approx(strength * num_inference_steps)
├── emitir progreso (confiar en callback, no calcular manualmente)
├── guardar imagen con metadata extra (reference_image + hash)
└── devolver CompletedEvent
```

## Cambios necesarios

### `request.py`

```python
class GenerationMode(str, Enum):
    TEXT_TO_IMAGE = "text_to_image"
    IMAGE_TO_IMAGE = "image_to_image"
    INPAINT = "inpaint"
    CONTROLNET = "controlnet"
    IP_ADAPTER = "ip_adapter"

@dataclass
class GenerateRequest:
    ...
    mode: Optional[GenerationMode] = None
    """Auto-detectado si no se especifica."""

    reference_image: Optional[Union[str, Path, Image.Image]] = None
    """
    str → ruta a archivo
    Path → ruta a archivo
    PIL.Image.Image → imagen ya en memoria
    None → txt2img normal
    """

    strength: float = 0.75
    """0.0 = sin cambios, 1.0 = máximo cambio."""

    resize_mode: str = "fit"
    """fit, crop, stretch, none"""
```

### `model_manager.py`

- `PipelineKey`:
  ```python
  @dataclass(frozen=True)
  class PipelineKey:
      model_path: str
      model_type: str
      mode: GenerationMode
      precision: str
      vram_profile: str
      tiny_vae: bool
      vae_path: str = ""
  ```

- Método `_load` debe elegir pipeline según `mode`:
  ```python
  def _get_pipeline_class(self, model_type: str, mode: GenerationMode):
      if mode == GenerationMode.IMAGE_TO_IMAGE:
          if model_type == "sdxl":
              return StableDiffusionXLImg2ImgPipeline
          return StableDiffusionImg2ImgPipeline
      if model_type == "sdxl":
          return StableDiffusionXLPipeline
      return StableDiffusionPipeline
  ```

- Limitar v2 oficialmente a SD 1.5 y SDXL. FLUX/SD3 no soportan img2img en esta fase.

### `generator.py` — ImageInputResolver

```python
class ImageInputResolver:
    """Resuelve y prepara imágenes de entrada."""

    def resolve(
        self,
        image_input: Union[str, Path, Image.Image],
        target_width: int,
        target_height: int,
        resize_mode: str = "fit",
    ) -> Image.Image:
        image = self._load(image_input)           # str/Path/PIL → PIL
        image = ImageOps.exif_transpose(image)    # corrige rotación de fotos
        image = image.convert("RGB")              # elimina canal alpha
        image = self._resize(image, target_width, target_height, resize_mode)
        return image

    def _resize(self, image, w, h, mode):
        if mode == "stretch":
            return image.resize((w, h))
        if mode == "fit":
            # mantiene proporción, rellena con negro
            ...
        if mode == "crop":
            # mantiene proporción, recorta centro
            ...
        # "none": solo ajusta a múltiplo de 8
        ...
```

### `generator.py` — flujo img2img

Si `request.reference_image` está presente:

1. Resolver la imagen con `ImageInputResolver`
2. Yield `ProgressEvent(percent=15, message="Cargando imagen de referencia")`
3. Yield `ProgressEvent(percent=20, message="Preparando imagen")`
4. Pasar `image=pil_image` y `strength=request.strength` al pipeline
5. **No depender del cálculo manual de steps.** Usar `callback_on_step_end` del pipeline para tracking real.
6. `estimated_steps = max(1, int(request.steps * request.strength))` solo para UI referencial

### `output.py` — metadata

Agregar campos extra para img2img:

```json
{
  "mode": "image_to_image",
  "reference_image": "C:/images/base.png",
  "reference_image_hash": "sha256:abc123...",
  "strength": 0.65,
  "resize_mode": "fit"
}
```

El hash sirve para tracking:
- Si movés o borrás la imagen original, sabés qué referencia se usó
- Detectar si dos generaciones usaron la misma imagen base

Usar `hashlib.sha256()` sobre los bytes de la imagen ya cargada (antes de redimensionar).

### `examples/console_picker.py`

- Preguntar: `¿Usar imagen de referencia? (s/N):`
- Si sí: pedir ruta del archivo
- `Strength (0.0-1.0, default 0.75):`
- `Resize mode [fit/crop/stretch/none] (default fit):`

## Archivos a modificar

| Archivo | Cambio |
|---------|--------|
| `v_imagen_generator/request.py` | + `GenerationMode`, `reference_image`, `strength`, `resize_mode` |
| `v_imagen_generator/model_manager.py` | PipelineKey con `mode`, PipelineFactory según mode |
| `v_imagen_generator/generator.py` | + `ImageInputResolver`, flujo img2img |
| `v_imagen_generator/output.py` | + metadata de referencia (mode, hash, strength) |
| `v_imagen_generator/__init__.py` | Exportar `GenerationMode` |
| `examples/console_picker.py` | + menú imagen de referencia + strength + resize |
| `tests/` | Tests nuevos (ver abajo) |

## Tests

| Test | Qué verifica |
|------|-------------|
| `test_img2img_request` | GenerateRequest con reference_image (str/Path/PIL) |
| `test_img2img_mode_auto_detection` | mode=IMAGE_TO_IMAGE cuando hay reference_image |
| `test_img2img_mode_overrides_auto` | mode explícito pisa detección automática |
| `test_img2img_accepts_pil_image` | Pasar PIL.Image en vez de str |
| `test_img2img_exif_transpose` | Fotos con EXIF rotation se corrigen |
| `test_img2img_png_alpha_converts_rgb` | PNG con alpha se convierte a RGB |
| `test_img2img_resize_mode_fit` | fit mantiene proporción |
| `test_img2img_resize_mode_crop` | crop recorta centro |
| `test_img2img_file_not_found` | Error si la imagen no existe |
| `test_img2img_strength_range` | Strength validado 0.0-1.0 |
| `test_txt2img_does_not_reload` | Sin reference_image no se recarga pipeline |
| `test_img2img_metadata_includes_hash` | Metadata tiene reference_image_hash |
| `test_img2img_with_fake_pipeline` | FakePipeline extendido para img2img |
| `test_img2img_pipeline_key` | PipelineKey diferente entre txt2img e img2img |

## Eventos de progreso (img2img)

```
 0%    queued
 5%    loading_model
15%    loading_reference_image
20%    preparing_image
25%    generating
25-90% steps reales (vía callback_on_step_end)
95%    saving
100%   completed
```

## Lo que NO incluye v2

Para mantener la simplicidad:

- ❌ Máscara / inpainting
- ❌ ControlNet preprocessors
- ❌ IP-Adapter
- ❌ Múltiples imágenes de referencia
- ❌ FLUX / SD3 (solo SD 1.5 y SDXL)
- ❌ Style reference separado

v2 debe hacer solo: **imagen base + prompt + strength → imagen modificada**. Nada más.

## API de ejemplo

```python
request = GenerateRequest(
    prompt="turn this character into dark fantasy pixel art",
    negative_prompt="blurry, realistic photo, bad anatomy",
    reference_image="C:/assets/character.png",
    strength=0.55,
    width=512,
    height=512,
    steps=30,
    cfg_scale=7.0,
    scheduler="dpmpp_2m",
)

async for event in generator.generate(request):
    if event.type == "progress":
        print(f"{event.percent:.1f}% - {event.message}")
    if event.type == "completed":
        print(event.result.images[0].path)
```

## Compatibilidad con otras features

| Feature | Compatible | Notas |
|---------|-----------|-------|
| LoRA | ✅ | Los LoRAs se aplican al pipeline img2img igual |
| VRAM profiles | ✅ | Mismas optimizaciones |
| CancellationToken | ✅ | Misma lógica |
| Metadata | ✅ | + campos de referencia |
| CLI | ✅ | Sin cambios en CLI |
| console_picker | ✅ | Solo agregar prompts |
| Pipeline cache | ✅ | PipelineKey incluye mode |
| Batch | ⚠️ | Solo batch_size=1 para img2img |
