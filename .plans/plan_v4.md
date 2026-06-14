# `v_imagen_generator` — Plan v4: ControlNet

> Control preciso de la generación usando imágenes de control
> (bordes, profundidad, pose, segmentación).

---

## ¿Qué es ControlNet?

ControlNet es una red neuronal auxiliar que se conecta al UNet del modelo de difusión para **guiar la generación** según una imagen de control. Cada tipo de ControlNet usa una representación diferente:

| Tipo | Entrada | Modelo | Ejemplo de uso |
|------|---------|--------|---------------|
| **Canny** | Bordes (edge detection) | `controlnet-canny-sdxl-1.0` | Mantener composición exacta |
| **Depth** | Mapa de profundidad | `controlnet-depth-sdxl-1.0` | Mantener perspectiva 3D |
| **OpenPose** | Esqueleto/pose | `controlnet-openpose-sdxl-1.0` | Mantener pose de persona |
| **MLSD** | Líneas rectas | `controlnet-mlsd-sdxl-1.0` | Arquitectura, interiores |

## Pipelines de Diffusers

| Combinación | Pipeline |
|-------------|----------|
| Texto + ControlNet | `StableDiffusionXLControlNetPipeline` |
| Imagen + ControlNet | `StableDiffusionXLControlNetImg2ImgPipeline` |
| Inpainting + ControlNet | `StableDiffusionXLControlNetInpaintPipeline` |

## Modelos requeridos

Cada ControlNet requiere descargar un modelo (~1.5 GB cada uno):

```
diffusers/controlnet-canny-sdxl-1.0
diffusers/controlnet-depth-sdxl-1.0
diffusers/controlnet-openpose-sdxl-1.0
diffusers/controlnet-mlsd-sdxl-1.0
```

Se pueden combinar **múltiples ControlNets** en una misma generación,
cada uno con su propio `conditioning_scale`.

## Cómo funciona (SDXL + Canny)

```python
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel
from diffusers.utils import load_image
import cv2
import numpy as np

# 1. Cargar ControlNet
controlnet = ControlNetModel.from_pretrained(
    "diffusers/controlnet-canny-sdxl-1.0",
    torch_dtype=torch.float16,
)

# 2. Cargar pipeline con ControlNet
pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    controlnet=controlnet,
    torch_dtype=torch.float16,
).to("cuda")

# 3. Preparar imagen de control (canny edges)
def make_canny(image_path):
    img = cv2.imread(image_path)
    edges = cv2.Canny(img, 100, 200)
    edges = edges[:, :, None]
    edges = np.concatenate([edges, edges, edges], axis=2)
    return Image.fromarray(edges)

control_image = make_canny("input.jpg").resize((1024, 1024))

# 4. Generar
image = pipe(
    prompt="a fantasy castle, volumetric lighting, 8k",
    negative_prompt="lowres, blurry, bad anatomy",
    image=control_image,
    controlnet_conditioning_scale=0.7,
    num_inference_steps=25,
).images[0]
```

## ControlNet + img2img

Se puede combinar ControlNet con img2img (plan v2) usando `StableDiffusionXLControlNetImg2ImgPipeline`:

```python
pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    controlnet=controlnet,
    torch_dtype=torch.float16,
).to("cuda")

image = pipe(
    prompt="a fantasy castle",
    image=init_image,          # img2img: imagen de partida
    control_image=edges,       # ControlNet: bordes
    strength=0.7,
    controlnet_conditioning_scale=0.5,
).images[0]
```

## Cambios necesarios

### `request.py`

```python
@dataclass
class GenerateRequest:
    ...
    control_image: Optional[str] = None
    """Ruta a la imagen de control (bordes, depth, pose)."""
    control_type: str = "canny"
    """Tipo de ControlNet: canny, depth, openpose, mlsd."""
    controlnet_conditioning_scale: float = 0.7
    """0.0 = sin control, 1.0 = control máximo."""
```

### `model_manager.py`

- Detectar qué tipo de ControlNet se pide
- En `_load`, si `request.control_image` está presente:
  1. Descargar/cargar el modelo ControlNet correspondiente (caché)
  2. Usar `StableDiffusionXLControlNetPipeline` en vez del normal
  3. Manejar `control_image` + `controlnet_conditioning_scale`
- `PipelineKey` debe incluir `control_type: str` (o "" si no se usa)
- Cachear modelos ControlNet entre generaciones

### `generator.py`

- Métodos de preprocesamiento:
  - `canny()` — detección de bordes con OpenCV
  - `depth()` — mapa de profundidad (requiere modelo adicional)
  - `openpose()` — detección de pose (requiere modelo adicional)
- Pasar `image=control_image` y `controlnet_conditioning_scale` al pipeline
- Si se combina con img2img, pasar ambas imágenes

### `examples/console_picker.py`

- Preguntar: `¿Usar ControlNet? (s/N):`
- Si sí: elegir tipo (canny/depth/pose), pedir imagen, conditioning scale

### Dependencias adicionales (`requirements.txt`)

```
opencv-python-headless>=4.8.0
```

Necesario para `cv2.Canny()` y otros preprocesamientos.

## Arquitectura de ControlNetManager

```
ControlNetManager
├── cache: Dict[str, ControlNetModel]
├── load(control_type: str) -> ControlNetModel
│   ├── canny → diffusers/controlnet-canny-sdxl-1.0
│   ├── depth → diffusers/controlnet-depth-sdxl-1.0
│   ├── openpose → diffusers/controlnet-openpose-sdxl-1.0
│   └── mlsd → diffusers/controlnet-mlsd-sdxl-1.0
│
├── preprocess(control_type, image_path) -> PIL.Image
│   ├── canny → cv2.Canny → edge image
│   ├── depth → MiDaS / DepthEstimator → depth map
│   ├── openpose → OpenPose detector → skeleton
│   └── mlsd → MLSD detector → line map
│
└── unload_all()
```

## Archivos a modificar

| Archivo | Cambio |
|---------|--------|
| `v_imagen_generator/request.py` | + `control_image`, `control_type`, `controlnet_conditioning_scale` |
| `v_imagen_generator/model_manager.py` | + ControlNetManager, integración con pipeline |
| `v_imagen_generator/generator.py` | Preprocesamiento + pase de control_image |
| `v_imagen_generator/__init__.py` | Posibles nuevos exports |
| `examples/console_picker.py` | + menú ControlNet |
| `requirements.txt` | + `opencv-python-headless` |
| `tests/` | Tests para ControlNet |

## Compatibilidad con otras features

| Feature | Compatible | Notas |
|---------|-----------|-------|
| LoRA | ✅ | ControlNet + LoRA se aplican juntos |
| img2img | ✅ | ControlNetImg2ImgPipeline |
| IP-Adapter | ✅ | Teóricamente compatible (experimental) |
| Batch | ✅ | Misma control_image para todas |
| VRAM | ⚠️ | ControlNet agrega ~1-2 GB extra |

## Limitaciones

- Descarga de ~1.5 GB por tipo de ControlNet
- OpenCV requerido para preprocesamiento (nueva dependencia)
- Depth + OpenPose requieren modelos adicionales de detección
- VRAM: ControlNet + SDXL puede llegar a ~8-9 GB (puede no entrar en RTX 3050 sin optimizaciones)
- Para RTX 3050 8GB: recomendar solo Canny (más liviano) y perfil VRAM "low"
