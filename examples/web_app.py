#!/usr/bin/env python3
"""Web UI para generar imágenes con v_imagen_generator usando FastAPI.

Uso:
    py -3.11 -m examples.web_app

    Luego abrí http://localhost:8000 en el navegador.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

# Asegurar que el proyecto sea importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from v_imagen_generator import (
    VImagenGenerator,
    GenerateRequest,
    LoraRequest,
    ProgressEvent,
    CompletedEvent,
    ErrorEvent,
    CancelledEvent,
)

# ---------------------------------------------------------------------------
# Config desde config.json
# ---------------------------------------------------------------------------

CONFIG_PATH = PROJECT_ROOT / "config.json"
try:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        _cfg = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    _cfg = {}

CHECKPOINTS_DIR = Path(_cfg.get("checkpoints_dir", "C:/_IA/ComfyUI/ComfyUI/models/checkpoints"))
LORAS_DIR = Path(_cfg.get("loras_dir", "C:/_IA/ComfyUI/ComfyUI/models/loras"))
VAE_DIR = Path(_cfg.get("vaes_dir", "C:/_IA/ComfyUI/ComfyUI/models/vae"))
OUTPUT_DIR = PROJECT_ROOT / _cfg.get("output_dir", ".output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

app = FastAPI(title="v_imagen_generator Web UI")

# Servir imágenes generadas
app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def scan_safetensors(directory: Path) -> list[dict]:
    if not directory.is_dir():
        return []
    files = sorted(directory.glob("*.safetensors"))
    return [
        {
            "name": f.stem,
            "path": str(f),
            "size_gb": round(f.stat().st_size / (1024**3), 2),
        }
        for f in files
    ]


_generator: VImagenGenerator | None = None


def get_generator() -> VImagenGenerator:
    global _generator
    if _generator is None:
        config_data = {
            "models_directory": str(CHECKPOINTS_DIR),
            "output_directory": str(OUTPUT_DIR),
            "default_model": None,
            "default_scheduler": "normal",
            "device": "cuda",
            "torch_dtype": "fp16",
            "vram_profile": "balanced",
            "save_metadata": True,
            "auto_create_output_dir": False,
            "models": {},
            "model_defaults": {},
        }
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(config_data, f, indent=2)
            tmp_cfg = f.name
        _generator = VImagenGenerator.from_json(tmp_cfg)
        try:
            os.unlink(tmp_cfg)
        except OSError:
            pass
    return _generator


# ---------------------------------------------------------------------------
# HTML page
# ---------------------------------------------------------------------------

HTML_PAGE = """
<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>v_imagen_generator</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, system-ui, sans-serif; background: #111; color: #eee; padding: 20px; }
  .container { max-width: 800px; margin: 0 auto; }
  h1 { font-size: 1.5rem; margin-bottom: 20px; color: #8af; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }
  label { display: block; margin-bottom: 4px; color: #888; font-size: 0.85rem; }
  select, input, textarea { width: 100%; padding: 8px; border: 1px solid #333; border-radius: 6px;
    background: #222; color: #eee; font-size: 0.9rem; }
  textarea { resize: vertical; font-family: inherit; }
  button { width: 100%; padding: 12px; background: #2563eb; color: #fff; border: none;
    border-radius: 8px; font-size: 1rem; cursor: pointer; }
  button:hover { background: #1d4ed8; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .progress { margin-top: 15px; padding: 10px; background: #1a1a2e; border-radius: 8px;
    text-align: center; display: none; }
  .bar { height: 8px; background: #333; border-radius: 4px; overflow: hidden; margin-top: 8px; }
  .bar-fill { height: 100%; background: #2563eb; width: 0%; transition: width 0.3s; }
  .result { margin-top: 15px; display: none; }
  .result img { width: 100%; border-radius: 8px; }
  .result-info { margin-top: 8px; color: #888; font-size: 0.85rem; }
  .error { margin-top: 15px; padding: 10px; background: #3b1a1a; border-radius: 8px; color: #f88; display: none; }
  .gallery { margin-top: 30px; }
  .gallery h2 { font-size: 1.1rem; color: #888; margin-bottom: 10px; }
  .gallery-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 10px; }
  .gallery-grid img { width: 100%; border-radius: 6px; cursor: pointer; border: 2px solid transparent; }
  .gallery-grid img:hover { border-color: #2563eb; }
  .flex { display: flex; gap: 10px; }
  .flex > * { flex: 1; }
</style>
</head>
<body>
<div class="container">
  <h1>🎨 v_imagen_generator <span id="cudaStatus" style="font-size:0.8rem;color:#666;font-weight:normal;"></span></h1>

  <form id="genForm">
    <div class="grid">
      <div>
        <label>Checkpoint</label>
        <select id="checkpoint" required></select>
      </div>
      <div>
        <label>VAE (opcional)</label>
        <select id="vae"><option value="">— ninguno —</option></select>
      </div>
    </div>

    <div class="flex" style="margin-top:10px">
      <div>
        <label>LoRA 1 (opcional)</label>
        <select id="lora1"><option value="">— ninguna —</option></select>
      </div>
      <div>
        <label>Peso</label>
        <input type="number" id="lora1w" value="0.8" min="0" max="2" step="0.05">
      </div>
    </div>
    <div class="flex" style="margin-top:10px">
      <div>
        <label>LoRA 2 (opcional)</label>
        <select id="lora2"><option value="">— ninguna —</option></select>
      </div>
      <div>
        <label>Peso</label>
        <input type="number" id="lora2w" value="0.4" min="0" max="2" step="0.05">
      </div>
    </div>

    <div style="margin-top:10px">
      <label>Prompt positivo</label>
      <textarea id="prompt" rows="2" required></textarea>
    </div>
    <div style="margin-top:10px">
      <label>Prompt negativo (opcional)</label>
      <textarea id="negative" rows="1"></textarea>
    </div>

    <div class="flex" style="margin-top:10px">
      <div>
        <label>Steps</label>
        <input type="number" id="steps" value="20" min="1" max="100">
      </div>
      <div>
        <label>CFG Scale</label>
        <input type="number" id="cfg" value="6.5" min="1" max="30" step="0.5">
      </div>
      <div>
        <label>Seed</label>
        <input type="number" id="seed" value="-1" placeholder="-1 = random">
      </div>
    </div>

    <div class="flex" style="margin-top:10px">
      <div>
        <label>Resolución</label>
        <input type="text" id="resolution" value="832x1216" placeholder="ancho x alto">
      </div>
      <div>
        <label>Sampler</label>
        <select id="sampler">
          <option value="euler">Euler</option>
          <option value="euler_a">Euler a</option>
          <option value="dpmpp_2m" selected>DPM++ 2M</option>
          <option value="dpmpp_2m_sde">DPM++ 2M SDE</option>
          <option value="dpmpp_sde">DPM++ SDE</option>
          <option value="ddim">DDIM</option>
          <option value="heun">Heun</option>
          <option value="unipc">UniPC</option>
        </select>
      </div>
      <div>
        <label>Schedule</label>
        <select id="scheduler">
          <option value="normal">Normal</option>
          <option value="simple">Simple</option>
          <option value="karras">Karras</option>
          <option value="exponential">Exponential</option>
          <option value="beta">Beta</option>
          <option value="sgm_uniform">SGM Uniform</option>
        </select>
      </div>
    </div>

    <div class="flex" style="margin-top:10px">
      <div>
        <label>CLIP stop_at_layer</label>
        <select id="clip_skip">
          <option value="0">0 (ninguno)</option>
          <option value="-1" selected>-1 (última capa)</option>
          <option value="-2">-2 (saltea 1)</option>
          <option value="-3">-3 (saltea 2)</option>
          <option value="-4">-4 (saltea 3)</option>
        </select>
      </div>
      <div>
        <label>Perfil VRAM</label>
        <select id="vram">
          <option value="balanced">Balanced</option>
          <option value="fast">Fast</option>
          <option value="low">Low VRAM</option>
        </select>
      </div>
      <div>
        <label>Cantidad</label>
        <input type="number" id="batch" value="1" min="1" max="4">
      </div>
    </div>

    <div style="margin-top:15px">
      <button type="submit" id="genBtn">Generar</button>
    </div>
  </form>

  <div class="progress" id="progress">
    <div id="progressMsg">Iniciando…</div>
    <div class="bar"><div class="bar-fill" id="progressBar"></div></div>
  </div>

  <div class="error" id="error"></div>
  <div class="result" id="result">
    <img id="resultImg">
    <div class="result-info" id="resultInfo"></div>
  </div>

  <div class="gallery" id="gallery">
    <h2>🖼️ Últimas imágenes</h2>
    <div class="gallery-grid" id="galleryGrid"></div>
  </div>
</div>

<script>
const API = "";

async function loadOptions() {
  try {
    const [ckpts, vaes, loras] = await Promise.all([
      fetch(API+"/api/checkpoints").then(r=>{ if(!r.ok) throw new Error("checkpoints: "+r.status); return r.json(); }),
      fetch(API+"/api/vaes").then(r=>{ if(!r.ok) throw new Error("vaes: "+r.status); return r.json(); }),
      fetch(API+"/api/loras").then(r=>{ if(!r.ok) throw new Error("loras: "+r.status); return r.json(); }),
    ]);
    const sel = id => document.getElementById(id);
    const fill = (list, selEl, label) => {
      selEl.innerHTML = "";
      const o = document.createElement("option");
      o.value = ""; o.text = "— " + label + " —";
      selEl.appendChild(o);
      list.forEach(item => {
        const o = document.createElement("option");
        o.value = item.path;
        o.text = item.name + (item.size_gb ? ` (${item.size_gb}GB)` : "");
        selEl.appendChild(o);
      });
    };
    if (ckpts.length === 0) {
      sel("checkpoint").innerHTML = "<option>No hay checkpoints</option>";
    } else {
      sel("checkpoint").innerHTML = "";
      ckpts.forEach(item => {
        const o = document.createElement("option");
        o.value = item.path;
        o.text = item.name + (item.size_gb ? " (" + item.size_gb + "GB)" : "");
        sel("checkpoint").appendChild(o);
      });
    }
    fill(vaes, sel("vae"), "ninguno");
    fill(loras, sel("lora1"), "ninguna");
    fill(loras, sel("lora2"), "ninguna");
    loadGallery();
    loadCudaStatus();
  } catch(e) {
    document.getElementById("error").textContent = "❌ Error al cargar opciones: " + e.message;
    document.getElementById("error").style.display = "block";
  }
}

async function loadCudaStatus() {
  try {
    const r = await fetch(API+"/api/cuda");
    const info = await r.json();
    const el = document.getElementById("cudaStatus");
    if (info.available) {
      el.innerHTML = `⚡ ${info.device} (${info.vram_free_gb}/${info.vram_total_gb}GB libre)`;
    } else {
      el.innerHTML = "⚠️ CPU (sin CUDA)";
    }
  } catch(e) {}
}

async function loadGallery() {
  try {
    const r = await fetch(API+"/api/gallery");
    const imgs = await r.json();
    const grid = document.getElementById("galleryGrid");
    grid.innerHTML = imgs.map(img =>
      `<a href="${API}/output/${img}" target="_blank"><img src="${API}/output/${img}"></a>`
    ).join("");
  } catch(e) {}
}

document.getElementById("genForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const val = id => document.getElementById(id).value;
  const sel = id => document.getElementById(id);

  const progress = sel("progress");
  const progressMsg = sel("progressMsg");
  const progressBar = sel("progressBar");
  const error = sel("error");
  const result = sel("result");

  progress.style.display = "block";
  error.style.display = "none";
  result.style.display = "none";
  sel("genBtn").disabled = true;

  const resMatch = val("resolution").match(/(\d+)\s*x\s*(\d+)/i);
  const w = resMatch ? parseInt(resMatch[1]) : 512;
  const h = resMatch ? parseInt(resMatch[2]) : 512;

  const body = {
    checkpoint: val("checkpoint"),
    prompt: val("prompt"),
    negative: val("negative"),
    vae: val("vae") || null,
    lora1: val("lora1") || null,
    lora1w: parseFloat(val("lora1w")),
    lora2: val("lora2") || null,
    lora2w: parseFloat(val("lora2w")),
    steps: parseInt(val("steps")),
    cfg: parseFloat(val("cfg")),
    seed: parseInt(val("seed")),
    width: w,
    height: h,
    sampler: val("sampler"),
    scheduler: val("scheduler"),
    clip_skip: 0,
    stop_at_clip_layer: parseInt(val("clip_skip")),
    vram: val("vram"),
    batch: Math.min(parseInt(val("batch")), 4),
  };

  try {
    const resp = await fetch(API+"/api/generate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const lines = decoder.decode(value).split("\\n").filter(l => l.trim());
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const data = JSON.parse(line.slice(6));

        if (data.type === "progress") {
          progressMsg.textContent = data.message;
          progressBar.style.width = data.percent + "%";
        } else if (data.type === "completed") {
          progressMsg.textContent = "✅ Completado";
          progressBar.style.width = "100%";
          result.style.display = "block";
          const info = data.result;
          const imgs = info.images || [];
          if (imgs.length > 0) {
            const imgPath = imgs[0].path;
            const filename = imgPath.split("/").pop().split("\\\\").pop();
            sel("resultImg").src = API+"/output/" + filename;
            sel("resultInfo").innerHTML =
              `Seed: ${imgs[0].seed} | ${imgs[0].width}x${imgs[0].height} | ` +
              `${info.elapsed_seconds.toFixed(1)}s` +
              (imgs.length > 1 ? ` | ${imgs.length} imágenes` : "");
          }
          loadGallery();
        } else if (data.type === "error") {
          error.textContent = "❌ " + data.message;
          error.style.display = "block";
        }
      }
    }
  } catch (e) {
    error.textContent = "❌ Error de conexión: " + e.message;
    error.style.display = "block";
  } finally {
    sel("genBtn").disabled = false;
  }
});

loadOptions();
</script>
</body>
</html>
"""

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


@app.get("/api/checkpoints")
async def list_checkpoints():
    return scan_safetensors(CHECKPOINTS_DIR)


@app.get("/api/loras")
async def list_loras():
    return scan_safetensors(LORAS_DIR)


@app.get("/api/vaes")
async def list_vaes():
    return scan_safetensors(VAE_DIR)


@app.get("/api/gallery")
async def list_gallery():
    files = sorted(OUTPUT_DIR.glob("*.png"), key=os.path.getmtime, reverse=True)[:20]
    return [f.name for f in files]


@app.get("/api/cuda")
async def cuda_info():
    import torch
    avail = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if avail else "CPU"
    free, total = torch.cuda.mem_get_info(0) if avail else (0, 0)
    return {
        "available": avail,
        "device": name,
        "vram_total_gb": round(total / (1024**3), 2) if avail else 0,
        "vram_free_gb": round(free / (1024**3), 2) if avail else 0,
    }


@app.post("/api/generate")
async def generate(request: Request):
    data = await request.json()

    # Resolver resolución
    w = data.get("width", 512)
    h = data.get("height", 512)

    # LoRAs
    loras = []
    if data.get("lora1"):
        loras.append(LoraRequest(path=data["lora1"], weight=data.get("lora1w", 0.8)))
    if data.get("lora2"):
        loras.append(LoraRequest(path=data["lora2"], weight=data.get("lora2w", 0.4)))

    # Batch limit
    batch = min(data.get("batch", 1), 4)

    guid = uuid.uuid4().hex

    gen_req = GenerateRequest(
        prompt=data["prompt"],
        negative_prompt=data.get("negative") or None,
        model_path=data["checkpoint"],
        vae_path=data.get("vae") or None,
        loras=loras,
        output_dir=str(OUTPUT_DIR),
        filename_prefix=guid,
        width=w,
        height=h,
        steps=data.get("steps", 20),
        cfg_scale=data.get("cfg", 7.0),
        seed=data.get("seed", -1),
        sampler=data.get("sampler", "euler"),
        scheduler=data.get("scheduler", "normal"),
        clip_skip=0,
        stop_at_clip_layer=data.get("stop_at_clip_layer", 0),
        vram_profile=data.get("vram", "balanced"),
        batch_size=batch,
        save_metadata=True,
        return_pil=False,
    )

    async def event_stream():
        gen = get_generator()
        try:
            async for event in gen.generate(gen_req):
                if isinstance(event, ProgressEvent):
                    yield f"data: {json.dumps({'type': 'progress', 'percent': event.percent, 'message': event.message})}\n\n"
                elif isinstance(event, CompletedEvent):
                    result_data = {
                        "type": "completed",
                        "result": {
                            "images": [
                                {"path": img.path, "seed": img.seed, "width": img.width, "height": img.height}
                                for img in event.result.images
                            ],
                            "elapsed_seconds": event.result.elapsed_seconds,
                        },
                    }
                    yield f"data: {json.dumps(result_data)}\n\n"
                elif isinstance(event, ErrorEvent):
                    yield f"data: {json.dumps({'type': 'error', 'message': str(event.message)})}\n\n"
                elif isinstance(event, CancelledEvent):
                    yield f"data: {json.dumps({'type': 'error', 'message': 'Generación cancelada'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import webbrowser
    print("🌐 Abriendo http://localhost:8000 ...")
    webbrowser.open("http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
