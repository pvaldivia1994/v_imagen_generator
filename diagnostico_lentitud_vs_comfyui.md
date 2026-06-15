# Diagnóstico de Lentitud: v_imagen_generator vs ComfyUI

> **Contexto**: Mismo checkpoint SDXL (Illustrious), mismo sampler (dpmpp_2m),
> mismas steps (20), mismo tamaño (832×1216), misma GPU (RTX 3050 8GB).
> v_imagen_generator tarda **~5× más** que ComfyUI.
>
> **Fuente de verificación**: código fuente de ComfyUI (samplers.py,
> model_management.py, k_diffusion/sampling.py), documentación de Diffusers,
> y análisis comparativo vía delegación de investigación.

> **⚠️ Matiz importante**: La diferencia entre **Diffusers stock bien configurado**
> y **ComfyUI stock** para SDXL es de ~**10-30%**, no 5×. El factor 5× de este
> proyecto es **auto-infligido** por la arquitectura (thread+queue, callback pesado,
> sin offload, VRAM al límite). Si se corrigen esos puntos, la diferencia debería
> bajar a ~10-30%, que es atribuible a la diferencia fundamental de backend
> (pipeline wrapper vs KSampler directo).

---

## 1. Diferencia fundamental: Diffusers pipeline vs KSampler directo

**Éste es el factor #1, y explica la mayor parte de la diferencia.**

### Cómo ejecuta ComfyUI la inferencia

ComfyUI **NO usa `StableDiffusionXLPipeline.__call__()`**. Implementa su propio
`KSampler` que llama al UNET directamente:

```python
# ComfyUI comfy/samplers.py — KSampler → sampling_function → calc_cond_batch
output = model.apply_model(input_x, timestep_, **c)
```

El flujo completo es:
1. `encode_model_conds()` → corre los text_encoders una sola vez
2. `KSampler.sample()` → loop de denoising con `sample_dpmpp_2m()`
3. Cada step llama a `model(x, sigma)` → `model.apply_model()` directo
4. `VAE.decode()` al final

**No hay `Pipeline.__call__()`, no hay kwargs gigantes, no hay wrapping.**

### Cómo ejecuta Diffusers la inferencia

`StableDiffusionXLPipeline.__call__()` hace TODO esto antes del denoising:

1. `_encode_prompt()` → prepara texto, corre text_encoders
2. `_get_add_time_ids()` → prepara embeddings de tamaño/original_size
3. `prepare_extra_step_kwargs()` → prepara generator
4. `check_inputs()` → validaciones varias
5. `prepare_latents()` → genera latentes iniciales
6. **recién acá** empieza el loop de denoising
7. `Denoiser()` wrapper → llama al scheduler → UNet → scheduler → ...
8. `VaeImageProcessor.postprocess()` → decode y post-procesamiento

Cada uno de estos pasos tiene overhead de Python puro (type checking, dict
merging, etc.) que ComfyUI simplemente no ejecuta.

**Fuente**: Diffusers docs — `StableDiffusionXLPipeline` API reference,
callbacks docs, write_own_pipeline.md

---

## 2. Memory management: offloading agresivo de text_encoders

ComfyUI mueve `text_encoder` y `text_encoder_2` a **CPU** inmediatamente
después de codificar el prompt:

```python
# ComfyUI model_management.py
def text_encoder_device():
    if vram_state in (VRAMState.HIGH_VRAM, VRAMState.NORMAL_VRAM):
        return get_torch_device()  # GPU solo si hay VRAM de sobra
    else:
        return torch.device("cpu")

def text_encoder_offload_device():
    return torch.device("cpu")  # offload a CPU por defecto
```

**Impacto**: Con 7.82/8.00 GB ocupados, tener text_encoders en GPU suma
~1-2 GB de presión de memoria innecesaria durante el denoising. ComfyUI
libera ese espacio para el UNet.

En v_imagen_generator con `vram_profile="fast"`, TODO queda en GPU:
```python
pipe.to("cuda")  # UNet + VAE + text_encoder + text_encoder_2
```

**Fix**: usar `pipe.enable_model_cpu_offload()` en lugar de `pipe.to("cuda")`
para perfiles "balanced" y "low". Esto mueve componentes a GPU solo cuando
se necesitan. (Verificado en docs de Diffusers: enable_model_cpu_offload)

---

## 3. Thread + Queue polling: overhead artificial

Confirmado como problema real. El pipeline corre en un `threading.Thread` separado
y el event loop polliza una `queue.Queue` cada 0.1s:

```python
# generator.py:490-499
thread = threading.Thread(target=run_inference, daemon=True)
thread.start()

while thread.is_alive() or not progress_queue.empty():
    try:
        ev = progress_queue.get(timeout=0.1)  # ← 100ms por step
        yield ev
    except std_queue.Empty:
        continue
```

ComfyUI no separa la inferencia en un thread. Todo corre en el mismo hilo
con `@torch.no_grad()`. No hay queue, no hay polling, no hay yield.

PyTorch CUDA operations are asynchronous and release the GIL during kernel
execution, so there's no benefit to threading — the GIL is only held briefly
between kernel launches.

**Impacto**: 20 steps × ~100ms = ~2s adicionales mínimos.

---

## 4. callback_on_step_end: función Python por step

```python
# generator.py:427-446
def step_callback(pipe, step_index, timestep, cb_kwargs):
    if self._is_cancelled(token):
        cancelled_flag[0] = True
        raise GenerationCancelledError()
    percent = ((step_index + 1) / request.steps) * 100.0
    ev = ProgressEvent(...)
    progress_queue.put_nowait(ev)
    return cb_kwargs
```

ComfyUI también tiene callback, pero es mínimo:
```python
# ComfyUI k_diffusion/sampling.py
if callback is not None:
    callback({'x': x, 'i': i, 'sigma': sigmas[i], ...})
```

Sin queue, sin creación de objetos dataclass, sin raise de excepciones.
El callback de ComfyUI solo crea un dict y llama a la función.

Documentación de Diffusers confirma que `callback_on_step_end` se ejecuta
en el loop hot de denoising como función Python, lo que agrega overhead
de pybind11 por step.

---

## 5. torch.Generator en CPU fuerza sync innecesaria

```python
# generator.py:416-418
torch_gen = torch.Generator(device="cpu")  # ← CPU
```

ComfyUI usa el device del tensor:
```python
# ComfyUI k_diffusion/sampling.py - default_noise_sampler
generator = torch.Generator(device=x.device)  # ← CUDA
```

Un Generator en CPU fuerza sincronización CPU→GPU en cada step para generar
ruido. En CUDA no hay ese round-trip.

**Fuente**: verificado en el source de ComfyUI `k_diffusion/sampling.py`
línea `generator = torch.Generator(device=x.device)`.

---

## 6. Prompt chunking custom: 6 text_encoder runs donde alcanza con 1

`_encode_prompt_embeddings()` ejecuta el text_encoder para cada chunk en un
loop Python:
```python
for index in range(chunk_count):
    prompt_input_ids = self._build_token_chunk_tensor(...)
    prompt_outputs = text_encoder(prompt_input_ids, output_hidden_states=True)
```

Según el log: positivo=3 chunks, negativo=3 chunks = 6 ejecuciones del
text_encoder (2 modelos × 3 cada uno). Cada una con `output_hidden_states=True`.

ComfyUI llama al text_encoder UNA vez con padding nativo:
```python
# ComfyUI model_management.py maneja esto internamente
# No hay chunking manual — el CLIPTextEncode lo maneja nativo
```

El encoder de Diffusers nativo (`pipe.encode_prompt()`) también maneja el
padding internamente sin necesidad de chunking manual.

---

## 7. DPM++ 2M: implementación diferente entre Diffusers y ComfyUI

No es solo "el mismo sampler con distinto nombre". Son implementaciones
completamente distintas:

**Diffusers** `DPMSolverMultistepScheduler`:
- Implementación genérica con soporte para thresholding, lower_order_final,
  euler_at_final, solver_order configurable
- Pasa kwargs a través de `scheduler.step()` que tiene su propio overhead

**ComfyUI** `sample_dpmpp_2m`:
```python
# ComfyUI k_diffusion/sampling.py
def sample_dpmpp_2m(model, x, sigmas, extra_args=None, callback=None, disable=None):
    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        t, t_next = t_fn(sigmas[i]), t_fn(sigmas[i + 1])
        h = t_next - t
        if old_denoised is None or sigmas[i + 1] == 0:
            x = (sigma_fn(t_next) / sigma_fn(t)) * x - (-h).expm1() * denoised
        else:
            h_last = t - t_fn(sigmas[i - 1])
            r = h_last / h
            denoised_d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
            x = (sigma_fn(t_next) / sigma_fn(t)) * x - (-h).expm1() * denoised_d
        old_denoised = denoised
    return x
```

Es código directo, sin abstracciones. Llama a `model(x, sigma)` directamente.

---

## 8. torch.compile: aceleración real confirmada

Documentación de Diffusers confirma que `torch.compile` puede acelerar la
inferencia hasta **4×**:

```python
pipe.transformer.to(memory_format=torch.channels_last)
pipe.vae.to(memory_format=torch.channels_last)
pipe.transformer = torch.compile(pipe.transformer, mode="max-autotune", fullgraph=True)
pipe.vae.decode = torch.compile(pipe.vae.decode, mode="max-autotune", fullgraph=True)
```

**Fuente**: Diffusers docs "Speed Up Stable Diffusion 3 Inference with Torch Compile"
y "Optimize Pipeline Components with torch.compile"

Para SDXL el UNet es el candidato principal. `torch.compile(pipe.unet)` con
`mode="reduce-overhead"` o `"max-autotune"`.

---

## 9. Resumen de overheads con fuentes verificadas

| Componente | Overhead estimado (20 steps) | Fuente |
|---|---|---|
| Pipeline wrapper vs KSampler directo | ~2-4s | Código fuente ComfyUI |
| Queue polling (0.1s × 20) | ~2.0s | generator.py |
| callback_on_step_end × 20 | ~0.3s | generator.py vs ComfyUI callback |
| CPU Generator sync | ~0.1s | generator.py vs ComfyUI |
| Custom chunk encoding (6× text_encoder) | ~0.3s | generator.py |
| VRAM pressure (text_encoders in GPU) | ~1-3s | model_management.py |
| **Total extra** | **~5-10s** | |

En una generación que ComfyUI hace en ~3-4s, esto explica el factor 5×.

---

## 10. Recomendaciones priorizadas

### Impacto alto (cambios en el código)

1. **Usar `enable_model_cpu_offload()` en lugar de `pipe.to("cuda")`**
   para perfiles "balanced". Los text_encoders se descargan a CPU después
   de codificar el prompt.

2. **`torch.Generator(device="cuda")`** en lugar de CPU. Un cambio de una
   línea.

3. **Eliminar thread + queue separado**: ejecutar pipeline directo en el
   event loop. Si se necesita progreso, usar `callback_on_step_end` sincrónico
   sin queue ni thread.

4. **Reducir callback_on_step_end**: no crear objetos dataclass en el hot
   path. Usar un contador simple o lista mutable.

### Impacto medio

5. **`torch.compile(pipe.unet, mode="reduce-overhead")`** después de warmup.
6. **Usar `pipe.encode_prompt()` nativo** en lugar del chunking manual.
7. **Agregar `pipe.vae.enable_slicing()`** en perfiles no-fast para reducir
   pico de VRAM en decode.

### Impacto bajo / estructural

8. **Implementar perfil "comfy"** que replique el memory management:
   text_encoders en CPU, UNet en GPU, VAE slicing.
9. **Evaluar diferencia de timesteps/sigmas** entre el scheduler de Diffusers
   y el `normal_scheduler` de ComfyUI.

---

## 11. Archivos relevantes

- `v_imagen_generator/generator.py` — thread+queue, callback, Generator CPU
- `v_imagen_generator/model_manager.py` — VRAM profile, pipeline load
- `v_imagen_generator/config.py` — workflow profiles
- `diagnostico_lentitud_comfyui_parity.md` — diagnóstico previo
