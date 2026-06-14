# `v_imagen_generator` — Plan v3: IP-Adapter

> Usar una imagen de referencia como "prompt visual".
> No reemplaza el pipeline, se agrega como adapter.

---

## ¿Qué es IP-Adapter?

IP-Adapter es un **adaptador liviano** que permite condicionar la generación con una imagen además del texto. No necesitás cambiar de pipeline — se agrega al pipeline existente con `load_ip_adapter()`.

**Casos de uso:**
- Transferencia de estilo: "generame esto con el estilo de esta imagen"
- Mantener identidad: "generame este personaje en diferentes poses"
- Combinar referencias: estilo de una imagen + contenido de otra

## Requisitos

| Recurso | Detalle |
|---------|---------|
| **Modelo IP-Adapter** | `h94/IP-Adapter` desde HuggingFace Hub |
| **Subfolder SDXL** | `sdxl_models` |
| **Peso SDXL** | `ip-adapter-plus_sdxl_vit-h.safetensors` (~400 MB) |
| **Image encoder** | `models/image_encoder` (CLIP ViT-H, ~1.5 GB) |
| **Descarga única** | Se cachea en `~/.cache/huggingface/hub/` |

## Cómo funciona

```python
from diffusers import StableDiffusionXLPipeline
from transformers import CLIPVisionModelWithProjection

# 1. Cargar image encoder
image_encoder = CLIPVisionModelWithProjection.from_pretrained(
    "h94/IP-Adapter",
    subfolder="models/image_encoder",
    torch_dtype=torch.float16,
)

# 2. Cargar pipeline normal
pipe = StableDiffusionXLPipeline.from_pretrained(
    model_path,
    image_encoder=image_encoder,
    torch_dtype=torch.float16,
)

# 3. Cargar IP-Adapter sobre el pipeline
pipe.load_ip_adapter(
    "h94/IP-Adapter",
    subfolder="sdxl_models",
    weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
)

# 4. Ajustar escala (0.0 = solo prompt, 1.0 = máxima influencia de la imagen)
pipe.set_ip_adapter_scale(0.6)

# 5. Generar pasando la imagen de referencia
image = pipe(
    prompt="a cat",
    ip_adapter_image=reference_pil_image,
    num_inference_steps=25,
).images[0]
```

## Diferencias con img2img

| Aspecto | img2img (v2) | IP-Adapter (v3) |
|---------|-------------|-----------------|
| Pipeline | Cambia a Img2ImgPipeline | Mismo pipeline txt2img |
| Modelo extra | ❌ No requiere | ✅ Image encoder + IP-Adapter (~1.9 GB) |
| Control | `strength` (cuánto ruido) | `ip_adapter_scale` (cuánto pesa la imagen) |
| Composición | La imagen define la composición | La imagen define estilo/color, el prompt define contenido |
| Múltiples imágenes | No | Sí, se pueden combinar varios adapters |

## Cambios necesarios

### `request.py`

```python
@dataclass
class GenerateRequest:
    ...
    ip_adapter_image: Optional[str] = None
    """Ruta a imagen para IP-Adapter (prompt visual)."""
    ip_adapter_scale: float = 0.6
    """0.0 = solo prompt, 1.0 = máxima influencia de la imagen."""
```

### `model_manager.py`

- Detectar si el modelo IP-Adapter ya fue descargado
- En `_load`, si `request.ip_adapter_image` está presente:
  1. Cargar `image_encoder` si no está cacheado
  2. Cargar IP-Adapter weights si no están cacheados
  3. Llamar `load_ip_adapter()` y `set_ip_adapter_scale()`
- Cachear image_encoder + IP-Adapter entre generaciones (no recargar si es el mismo)
- `PipelineKey` debe incluir `use_ip_adapter: bool`

### `generator.py`

- Si `request.ip_adapter_image` está presente:
  1. Cargar imagen con PIL
  2. Pasarla como `ip_adapter_image` al pipeline

### `examples/console_picker.py`

- Preguntar: `¿Usar IP-Adapter (imagen como prompt visual)? (s/N):`
- Si sí: pedir ruta + escala

## Archivos a modificar

| Archivo | Cambio |
|---------|--------|
| `v_imagen_generator/request.py` | + `ip_adapter_image`, `ip_adapter_scale` |
| `v_imagen_generator/model_manager.py` | Cargar image_encoder, IP-Adapter, cache management |
| `v_imagen_generator/generator.py` | Pasar ip_adapter_image al pipeline |
| `v_imagen_generator/__init__.py` | Sin cambios |
| `examples/console_picker.py` | + menú IP-Adapter |
| `tests/` | Tests para IP-Adapter |

## Limitaciones

- Dependencia de HuggingFace Hub (descarga única de ~1.9 GB)
- No funciona offline sin haber descargado antes los modelos
- Image encoder ocupa VRAM adicional (~500 MB)
- Requiere internet para la primera vez

## Compatibilidad con otras features

- **IP-Adapter + LoRA**: compatible (se aplican juntos)
- **IP-Adapter + img2img**: técnicamente posible (plan v4+)
- **IP-Adapter + batch**: compatible
