# `v_imagen_generator` - Plan v5: ComfyUI parity and model-family workflows

> Objetivo: acercar el resultado visual del proyecto al de ComfyUI cuando se usan
> checkpoints SDXL, Illustrious, ZImageTurbo, SD 1.5 y Pony, especialmente en el
> `web example` y en el flujo simple de texto a imagen.

---

## Contexto y diagnostico

El proyecto ya tiene una base solida:

- `VImagenGenerator` expone una API clara.
- `ModelManager` cachea pipelines y permite hot-swap de scheduler y LoRAs.
- `DiffusionGenerator` emite eventos async, maneja cancelacion y guarda metadata.
- `examples/web_app.py` ya funciona como frontend simple.

Pero hoy el sistema se aleja de ComfyUI por varias razones estructurales:

1. El motor no ejecuta el grafo de ComfyUI, sino Diffusers.
2. La eleccion de modelo es demasiado generica para familias reales de checkpoints.
3. Los presets visibles del web example no estan modelados como workflows.
4. El tratamiento de prompt/CLIP es funcional, pero no reproduce bien la semantica
   de ComfyUI para modelos SDXL-like.
5. No existe una capa de "perfil de workflow" que agrupe resolucion, sampler,
   scheduler, cfg, clip skip, VAE y VRAM profile por familia de checkpoint.

Esto significa que "mismos parametros" no implica "mismo resultado". El plan debe
corregir eso en la capa de configuracion y en la capa de UI, no solo en el backend.

---

## Meta principal

Definir y aplicar perfiles de generacion por familia de checkpoint para que el
proyecto reproduzca de forma estable la experiencia "simple" de ComfyUI.

Familias objetivo:

- SDXL
- Illustrious
- ZImageTurbo
- SD 1.5
- Pony

---

## Principios de diseno

### 1. Workflow first

La unidad de configuracion debe ser el "workflow profile", no solo campos sueltos.
Un perfil agrupa:

- modelo o familia de modelo
- resolucion
- steps
- cfg
- sampler
- scheduler
- clip skip / stop_at_clip_layer
- negative prompt policy
- VAE policy
- VRAM profile

### 2. Familia de checkpoint antes que heuristica suelta

No basta con detectar `sdxl` vs `sd15`.
Se necesita una capa de familia:

- `sd15`
- `sdxl`
- `sdxl_turbo`
- `pony_sdxl`
- `illustrious_sdxl`
- `zimage_turbo`

La familia decide el perfil por defecto y las validaciones.

### 3. Paridad por defecto

El `web example` debe abrir ya cerca del workflow objetivo.
No debe obligar al usuario a saber que hay diferencias entre Diffusers y ComfyUI.

### 4. Fidelidad medible

Cada cambio debe verificarse con:

- tests unitarios de resolucion de perfil
- tests de prompts largos y clip skip
- tests de mapping de familia de modelo
- renders comparativos contra outputs de referencia de ComfyUI

---

## Diagnostico por area del proyecto

### `v_imagen_generator/request.py`

Estado actual:

- El request tiene los campos basicos para text-to-image.
- Ya soporta `clip_skip` y `stop_at_clip_layer`.
- No existe una capa de perfil de workflow.

Problema:

- Los consumidores deben pasar demasiados valores manualmente.
- No hay validacion por familia de checkpoint.

### `v_imagen_generator/model_manager.py`

Estado actual:

- Decide pipeline por `model_type`.
- Aplica scheduler y LoRAs in-place.
- Tiene heuristicas de deteccion por nombre/tamano/header.

Problema:

- La deteccion todavia es generica para checkpoints reales como Illustrious y Pony.
- No hay tabla de familias con defaults y restricciones propias.
- La configuracion del scheduler es correcta como aproximacion, pero no como
  contrato de paridad.

### `v_imagen_generator/generator.py`

Estado actual:

- Construye kwargs para Diffusers.
- Aplica clip skip via `stop_at_clip_layer`.
- Trunca prompts largos para evitar warnings de CLIP.

Problema:

- El truncado actual es una defensa, no una estrategia de paridad.
- Falta un modo de encoding mas cercano al comportamiento SDXL-like de ComfyUI.
- Falta separar "prompt normal", "prompt SDXL-like" y "prompt turbo".

### `v_imagen_generator/output.py`

Estado actual:

- Guarda PNG + JSON sidecar.
- Mete metadata de prompt, seed, sampler, scheduler, etc.

Problema:

- La metadata no registra el perfil de workflow.
- No registra la familia efectiva del modelo ni los defaults aplicados.
- Dificulta auditar por que dos renders iguales no salen iguales.

### `examples/web_app.py`

Estado actual:

- Tiene una UI funcional.
- Deja elegir checkpoint, VAE, LoRA, sampler, scheduler, clip skip, batch.
- Envia los valores al backend.

Problema:

- La UI no opera como "workflow preset" sino como formulario manual.
- El usuario tiene que saber que valores usar para cada familia.
- No hay modo "usar perfil de ComfyUI" por checkpoint.

### `examples/console_picker.py`

Estado actual:

- Muy util para exploracion manual.

Problema:

- Mismos sintomas que el web example: demasiado parametrico, poco orientado a
  workflow.

---

## Plan de mejora

### Fase 1 - Introducir perfiles de workflow

Crear una capa nueva de perfiles por familia de checkpoint.

Archivos afectados:

- `v_imagen_generator/config.py`
- `v_imagen_generator/request.py`
- `v_imagen_generator/model_manager.py`
- `v_imagen_generator/output.py`

Tareas:

1. Definir una estructura de perfil, por ejemplo:

```python
@dataclass
class WorkflowProfile:
    name: str
    family: str
    width: int
    height: int
    steps: int
    cfg_scale: float
    sampler: str
    scheduler: str
    stop_at_clip_layer: int
    vram_profile: str
    default_negative_prompt: str | None = None
    preferred_vae: str | None = None
```

2. Agregar perfiles iniciales:

- `sdxl_default`
- `illustrious_default`
- `pony_default`
- `sd15_default`
- `zimage_turbo_default`

3. Permitir que `GenerateRequest` reciba `workflow_profile` o una referencia de
   perfil resuelta por el frontend.

4. Hacer que el backend aplique esos defaults solo cuando el request no los
   sobreescriba.

Criterio de aceptacion:

- El proyecto puede crear un request desde un perfil sin repetir todos los campos.
- El mismo perfil produce siempre la misma combinacion de defaults.

---

### Fase 2 - Clasificacion de modelo por familia

Archivos afectados:

- `v_imagen_generator/model_manager.py`
- `examples/web_app.py`
- `examples/console_picker.py`

Tareas:

1. Separar `model_type` de `model_family`.

2. Resolver familias conocidas por:

- nombre del archivo
- metadata del safetensors
- `settings.models`
- override manual del usuario

3. Tratar Illustrious y Pony como variantes SDXL, pero con defaults propios.

4. Tratar ZImageTurbo como familia turbo con configuracion especial.

5. Mantener SD 1.5 como rama propia.

Criterio de aceptacion:

- Un checkpoint Illustrious no debe caer en SD 1.5 por error.
- Pony debe resolverse como SDXL-like con su propio perfil.
- ZImageTurbo debe poder usar un perfil turbo sin que el usuario ajuste todo a mano.

---

### Fase 3 - Paridad de prompt y CLIP

Archivos afectados:

- `v_imagen_generator/generator.py`
- `v_imagen_generator/request.py`

Tareas:

1. Definir politica de prompt por familia:

- SD 1.5: limite simple de tokens.
- SDXL-like: tratarlo como prompt dual-encoder / SDXL-style.
- Turbo: usar prompts cortos y validacion agresiva.

2. Hacer que el recorte de prompt sea consistente y visible:

- warning claro
- metadata con prompt truncado
- numero de tokens original y final

3. Mantener `stop_at_clip_layer` como contrato prioritario.

4. Agregar validacion especifica para prompts demasiado largos en familias que
   son muy sensibles a truncado.

Criterio de aceptacion:

- El usuario ve en logs y metadata cuando un prompt fue recortado.
- El proyecto no oculta el problema y no genera diferencias silenciosas.

---

### Fase 4 - Alinear el `web example` a un workflow real

Archivos afectados:

- `examples/web_app.py`
- `examples/console_picker.py`

Tareas:

1. Agregar selector de perfil de workflow en la UI.

2. Al cambiar checkpoint, autoseleccionar el perfil sugerido:

- SDXL
- Illustrious
- Pony
- SD 1.5
- ZImageTurbo

3. Prellenar:

- resolucion
- steps
- cfg
- sampler
- scheduler
- clip skip
- vram profile

4. Mantener edicion manual, pero partir de defaults correctos.

5. Reflejar en pantalla el perfil activo y la familia detectada.

Criterio de aceptacion:

- El usuario abre la web y ya esta cerca del resultado de ComfyUI.
- No necesita memorizar combinaciones de sampler y scheduler por familia.

---

### Fase 5 - Metadata y trazabilidad

Archivos afectados:

- `v_imagen_generator/output.py`
- `v_imagen_generator/generator.py`

Tareas:

1. Guardar en metadata:

- `workflow_profile`
- `model_family`
- `detected_model_type`
- `prompt_token_count`
- `prompt_truncated`
- `negative_prompt_token_count`
- `negative_prompt_truncated`

2. Guardar los defaults efectivos aplicados por el perfil.

3. Registrar si el resultado vino de un override manual o de un perfil.

Criterio de aceptacion:

- Si dos renders difieren, se puede explicar por metadata.

---

### Fase 6 - Tests de paridad

Archivos afectados:

- `tests/`

Tareas:

1. Agregar tests de resolucion de familia:

- Illustrious -> SDXL-like
- Pony -> SDXL-like
- SD 1.5 -> SD15
- ZImageTurbo -> turbo family

2. Agregar tests de aplicacion de perfiles:

- defaults correctos por familia
- overrides del usuario ganan sobre el perfil

3. Agregar tests de prompt truncation:

- warning
- metadata
- no crash

4. Agregar tests del web payload:

- valores correctos al cambiar checkpoint
- perfil correcto al abrir la pagina

5. Agregar pruebas comparativas basicas con imagen de referencia:

- mismo seed
- mismo checkpoint
- mismo perfil
- resultado estable dentro de lo esperable

Criterio de aceptacion:

- Hay cobertura de la capa de perfiles y de la capa de familia.
- Los tests ya no validan solo mecánica interna, sino tambien experiencia de uso.

---

## Orden de implementacion recomendado

1. Perfiles de workflow.
2. Clasificacion de modelo por familia.
3. Paridad de prompt y CLIP.
4. UI del web example basada en perfil.
5. Metadata y trazabilidad.
6. Tests de paridad y comparacion visual.

---

## Riesgos

### Riesgo 1 - Overfitting a un solo workflow

Si solo se copia el JSON de un workflow, el proyecto mejorara para ese caso pero no
para las otras familias.

Mitigacion:

- perfiles separados por familia
- defaults editables
- tests por checkpoint

### Riesgo 2 - Differences entre Diffusers y ComfyUI

Aunque se alineen parametros, el motor subyacente sigue siendo Diffusers.

Mitigacion:

- asumir paridad "practica", no bit-identical
- validar por comparacion visual

### Riesgo 3 - Prompt truncation silencioso

Los prompts largos pueden cambiar mucho el estilo final sin que el usuario lo note.

Mitigacion:

- warnings visibles
- metadata
- validacion por familia

### Riesgo 4 - ZImageTurbo puede requerir reglas especiales

Los modelos turbo suelen ser mas sensibles a steps y cfg.

Mitigacion:

- mantener perfil turbo aislado
- validar empiricamente con renders de referencia

---

## Definition of Done

Se considera completa esta mejora cuando:

- El `web example` abre con un workflow cercano al objetivo.
- Illustrious y Pony se resuelven como SDXL-like de forma consistente.
- SD 1.5 sigue funcionando con su propio perfil.
- ZImageTurbo tiene un perfil turbo dedicado.
- El usuario puede generar sin pelearse con 10 parametros manuales.
- Las diferencias con ComfyUI quedan reducidas a las limitaciones del backend, no a errores de configuracion.

---

## Resultado esperado

Despues de este plan, el proyecto deberia comportarse como una "interpretacion
de ComfyUI" para uso simple:

- el usuario elige checkpoint
- el sistema selecciona familia y perfil
- el frontend muestra defaults correctos
- el backend aplica el mismo contrato de generacion
- la metadata deja rastro de la configuracion efectiva

Eso es lo mas cercano a ComfyUI que puede lograrse sin reimplementar el grafo
completo dentro de la libreria.
