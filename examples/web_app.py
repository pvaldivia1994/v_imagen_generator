#!/usr/bin/env python3
"""Web UI para generar imágenes con v_imagen_generator usando FastAPI.

Uso:
    py -3.11 -m examples.web_app

    Luego abrí http://localhost:8000 en el navegador.
"""

from __future__ import annotations

import logging
import json
import os
import sys
import threading
import uuid
from pathlib import Path
from queue import Queue, Empty
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from v_imagen_generator import (
    VImagenGenerator,
    GenerateRequest,
    LoraRequest,
)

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

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

logger = logging.getLogger("examples.web_app")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logging.getLogger("v_imagen_generator").setLevel(logging.INFO)
logger.setLevel(logging.INFO)

app = FastAPI(title="v_imagen_generator Web UI")
app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")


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
_cancel_flags: dict[str, threading.Event] = {}


def get_generator() -> VImagenGenerator:
    global _generator
    if _generator is None:
        import torch
        runtime_cuda = torch.cuda.is_available()
        config_data = {
            "models_directory": str(CHECKPOINTS_DIR),
            "output_directory": str(OUTPUT_DIR),
            "default_model": None,
            "default_scheduler": "normal",
            "device": "cuda" if runtime_cuda else "cpu",
            "torch_dtype": "fp16" if runtime_cuda else "fp32",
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
        logger.info(
            "Generator config initialized | device=%s | torch_dtype=%s | cuda=%s",
            config_data["device"],
            config_data["torch_dtype"],
            runtime_cuda,
        )
        try:
            os.unlink(tmp_cfg)
        except OSError:
            pass
    return _generator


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
  .details { margin-top: 15px; display: none; }
  .detail-card { margin-top: 10px; padding: 12px; background: #15151f; border: 1px solid #262636; border-radius: 10px; }
  .detail-card h3 { font-size: 0.95rem; color: #a5b4fc; margin-bottom: 8px; }
  .detail-grid { display: grid; grid-template-columns: 160px 1fr; gap: 6px 12px; font-size: 0.85rem; }
  .detail-key { color: #8b8fa3; }
  .detail-value { color: #e5e7eb; word-break: break-word; }
  .log-box { margin-top: 10px; padding: 12px; background: #0b0b10; border: 1px solid #262636; border-radius: 10px; max-height: 260px; overflow: auto; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.78rem; line-height: 1.45; white-space: pre-wrap; }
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
  <h1>v_imagen_generator <span id="cudaStatus" style="font-size:0.8rem;color:#666;font-weight:normal;">Detectando CUDA...</span></h1>

  <form id="genForm">
    <div class="grid">
      <div>
        <label>Checkpoint</label>
        <select id="checkpoint" required></select>
      </div>
      <div>
        <label>VAE (opcional)</label>
        <select id="vae"><option value="">- ninguno -</option></select>
      </div>
    </div>

    <div class="flex" style="margin-top:10px">
      <div>
        <label>LoRA 1 (opcional)</label>
        <select id="lora1"><option value="">- ninguna -</option></select>
      </div>
      <div>
        <label>Peso</label>
        <input type="number" id="lora1w" value="0.8" min="0" max="2" step="0.05">
      </div>
    </div>
    <div class="flex" style="margin-top:10px">
      <div>
        <label>LoRA 2 (opcional)</label>
        <select id="lora2"><option value="">- ninguna -</option></select>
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
      <div class="flex">
        <button type="submit" id="genBtn">Generar</button>
        <button type="button" id="stopBtn" disabled style="background:#7c2d12">Stop</button>
      </div>
    </div>
  </form>

  <div class="progress" id="progress">
    <div id="progressMsg">Iniciando...</div>
    <div class="bar"><div class="bar-fill" id="progressBar"></div></div>
  </div>

  <div class="error" id="error"></div>
  <div class="result" id="result">
    <img id="resultImg">
    <div class="result-info" id="resultInfo"></div>
  </div>

  <div class="details" id="details">
    <div class="detail-card">
      <h3>Configuración efectiva</h3>
      <div class="detail-grid" id="configGrid"></div>
    </div>
    <div class="detail-card">
      <h3>Estado del backend</h3>
      <div class="detail-grid" id="backendGrid"></div>
    </div>
    <div class="detail-card">
      <h3>Log de ejecución</h3>
      <div class="log-box" id="eventLog"></div>
    </div>
  </div>

  <div class="gallery" id="gallery">
    <h2>Ultimas imagenes</h2>
    <div class="gallery-grid" id="galleryGrid"></div>
  </div>
</div>

<script>
const API = "";
const INITIAL_CUDA_INFO = __INITIAL_CUDA_INFO__;
const PROFILE_PRESETS = {
  "sd15_default": {
    family: "sd15",
    width: 512, height: 512, steps: 25, cfg: 7.5,
    sampler: "euler", scheduler: "euler", clip_skip: "0", vram: "balanced"
  },
  "sdxl_default": {
    family: "sdxl",
    width: 1024, height: 1024, steps: 25, cfg: 7.0,
    sampler: "dpmpp_2m", scheduler: "normal", clip_skip: "-1", vram: "balanced"
  },
  "illustrious_default": {
    family: "illustrious_sdxl",
    width: 832, height: 1216, steps: 20, cfg: 6.5,
    sampler: "dpmpp_2m", scheduler: "normal", clip_skip: "-1", vram: "balanced"
  },
  "pony_default": {
    family: "pony_sdxl",
    width: 1024, height: 1024, steps: 25, cfg: 6.0,
    sampler: "dpmpp_2m", scheduler: "karras", clip_skip: "-1", vram: "balanced"
  },
  "zimage_turbo_default": {
    family: "zimage_turbo",
    width: 1024, height: 1024, steps: 8, cfg: 1.0,
    sampler: "euler", scheduler: "normal", clip_skip: "0", vram: "fast"
  }
};

let activeWorkflowProfile = "sdxl_default";
let activeRequestId = null;
let activeAbortController = null;
let latestCudaInfo = INITIAL_CUDA_INFO;
let currentRunLog = [];
const LAST_GENERATION_STORAGE_KEY = "v_imagen_generator.last_generation";

function safeJsonParse(text) {
  try { return JSON.parse(text); } catch (e) { return null; }
}

function loadLastGeneration() {
  try { return safeJsonParse(localStorage.getItem(LAST_GENERATION_STORAGE_KEY)); } catch (e) { return null; }
}

function saveLastGeneration(data) {
  try { localStorage.setItem(LAST_GENERATION_STORAGE_KEY, JSON.stringify(data)); } catch (e) {}
}

function buildDetailEntriesFromObject(obj, preferredKeys = []) {
  const entries = [];
  const seen = new Set();
  for (const key of preferredKeys) {
    if (obj && Object.prototype.hasOwnProperty.call(obj, key)) { entries.push([key, obj[key]]); seen.add(key); }
  }
  for (const [key, value] of Object.entries(obj || {})) {
    if (!seen.has(key)) { entries.push([key, value]); }
  }
  return entries;
}

function renderLastGeneration(data) {
  if (!data) return;
  const configGrid = document.getElementById("configGrid");
  const backendGrid = document.getElementById("backendGrid");
  const result = document.getElementById("result");
  const resultImg = document.getElementById("resultImg");
  const resultInfo = document.getElementById("resultInfo");
  const logEl = document.getElementById("eventLog");
  if (data.config_entries) { configGrid.innerHTML = ""; setDetailsGrid("configGrid", data.config_entries); }
  if (data.backend_entries) { backendGrid.innerHTML = ""; setDetailsGrid("backendGrid", data.backend_entries); }
  if (Array.isArray(data.log_lines)) { currentRunLog = data.log_lines.slice(); logEl.textContent = currentRunLog.join(String.fromCharCode(10)); }
  if (data.result_info_html) { resultInfo.innerHTML = data.result_info_html; result.style.display = "block"; }
  if (data.result_image_src) { resultImg.src = data.result_image_src; result.style.display = "block"; }
}

function buildGenerationSnapshot(body, cudaInfo, extras = {}) {
  const configEntries = buildDetailEntriesFromObject({
    request_id: body.request_id, checkpoint: body.checkpoint, model_family: body.model_family,
    workflow_profile: body.workflow_profile, prompt: body.prompt, negative: body.negative || "",
    width: body.width, height: body.height, steps: body.steps, cfg: body.cfg,
    sampler: body.sampler, scheduler: body.scheduler, seed: body.seed, batch: body.batch,
    clip_skip: body.stop_at_clip_layer, vram: body.vram, vae: body.vae || "",
    lora1: body.lora1 || "", lora1w: body.lora1w, lora2: body.lora2 || "", lora2w: body.lora2w,
    timestamp: new Date().toLocaleString(), status: extras.status || "running",
  }, ["timestamp", "status", "request_id", "checkpoint", "model_family", "workflow_profile", "width", "height", "steps", "cfg", "sampler", "scheduler", "seed", "batch", "clip_skip", "vram"]
  ).map(([key, value]) => [key, Array.isArray(value) ? value.join(", ") : String(value)]);

  const backendEntries = buildDetailEntriesFromObject({
    device: cudaInfo?.device || "unknown", available: cudaInfo?.available ? "yes" : "no",
    torch_version: cudaInfo?.torch_version || "", torch_cuda_version: cudaInfo?.torch_cuda_version || "",
    xformers_available: cudaInfo?.xformers_available ? "yes" : "no",
    vram_free_gb: cudaInfo?.vram_free_gb ?? 0, vram_total_gb: cudaInfo?.vram_total_gb ?? 0,
    elapsed_seconds: extras.elapsed_seconds ?? "", image_count: extras.image_count ?? "",
    model_type: extras.model_type || "", model_family_loaded: extras.model_family_loaded || "",
    workflow_profile_loaded: extras.workflow_profile_loaded || "",
  }, ["device", "available", "torch_version", "torch_cuda_version", "xformers_available", "vram_free_gb", "vram_total_gb", "elapsed_seconds", "image_count", "model_type", "model_family_loaded", "workflow_profile_loaded"]
  ).map(([key, value]) => [key, String(value)]);

  return {
    request_id: body.request_id, config_entries: configEntries, backend_entries: backendEntries,
    log_lines: currentRunLog.slice(), result_info_html: extras.result_info_html || "",
    result_image_src: extras.result_image_src || "",
  };
}

function inferProfileFromCheckpoint(name) {
  const v = (name || "").toLowerCase();
  if (v.includes("illustrious")) return "illustrious_default";
  if (v.includes("pony")) return "pony_default";
  if (v.includes("zimage")) return "zimage_turbo_default";
  if (v.includes("sd15") || v.includes("1.5") || v.includes("v1")) return "sd15_default";
  return "sdxl_default";
}

function applyProfile(profileName) {
  const profile = PROFILE_PRESETS[profileName] || PROFILE_PRESETS.sdxl_default;
  activeWorkflowProfile = profileName in PROFILE_PRESETS ? profileName : "sdxl_default";
  const setVal = (id, value) => { document.getElementById(id).value = String(value); };
  setVal("resolution", profile.width + "x" + profile.height);
  setVal("steps", profile.steps);
  setVal("cfg", profile.cfg);
  setVal("sampler", profile.sampler);
  setVal("scheduler", profile.scheduler);
  setVal("clip_skip", profile.clip_skip);
  setVal("vram", profile.vram);
}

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
      o.value = ""; o.text = "- " + label + " -";
      selEl.appendChild(o);
      list.forEach(item => {
        const o = document.createElement("option");
        o.value = item.path;
        o.text = item.name + (item.size_gb ? " (" + item.size_gb + "GB)" : "");
        selEl.appendChild(o);
      });
    };
    const checkpointSel = sel("checkpoint");
    checkpointSel.innerHTML = "";
    ckpts.forEach(item => {
      const o = document.createElement("option");
      o.value = item.path;
      o.text = item.name + (item.size_gb ? " (" + item.size_gb + "GB)" : "");
      checkpointSel.appendChild(o);
    });
    checkpointSel.addEventListener("change", () => {
      applyProfile(inferProfileFromCheckpoint(checkpointSel.value));
    });
    applyProfile(inferProfileFromCheckpoint(checkpointSel.value));
    fill(vaes, sel("vae"), "ninguno");
    fill(loras, sel("lora1"), "ninguna");
    fill(loras, sel("lora2"), "ninguna");
    loadGallery();
    loadCudaStatus(INITIAL_CUDA_INFO);
    const saved = loadLastGeneration();
    if (saved) { renderLastGeneration(saved); }
  } catch(e) {
    document.getElementById("error").textContent = "Error al cargar opciones: " + e.message;
    document.getElementById("error").style.display = "block";
  }
}

function renderCudaStatus(info) {
  const el = document.getElementById("cudaStatus");
  if (!info) { el.textContent = "CUDA desconocido"; return; }
  if (info.available) {
    el.textContent = info.device + " (" + info.vram_free_gb + "/" + info.vram_total_gb + "GB libre)";
  } else {
    el.textContent = "CPU (sin CUDA)";
  }
}

async function loadCudaStatus(initialInfo) {
  try {
    if (initialInfo) { latestCudaInfo = initialInfo; renderCudaStatus(initialInfo); }
    const r = await fetch(API+"/api/cuda");
    latestCudaInfo = await r.json();
    renderCudaStatus(latestCudaInfo);
  } catch(e) {}
}

async function loadGallery() {
  try {
    const r = await fetch(API+"/api/gallery");
    const imgs = await r.json();
    const grid = document.getElementById("galleryGrid");
    grid.innerHTML = imgs.map(img =>
      '<a href="' + API + '/output/' + img + '" target="_blank"><img src="' + API + '/output/' + img + '"></a>'
    ).join("");
  } catch(e) {}
}

function escapeHtml(text) { return String(text).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }

function setDetailsGrid(gridId, entries) {
  const grid = document.getElementById(gridId);
  grid.innerHTML = entries.map(([key, value]) =>
    '<div class="detail-key">' + escapeHtml(key) + '</div><div class="detail-value">' + escapeHtml(value) + '</div>'
  ).join("");
}

function appendLog(line) {
  currentRunLog.push(line);
  const logEl = document.getElementById("eventLog");
  logEl.textContent = currentRunLog.join(String.fromCharCode(10));
  logEl.scrollTop = logEl.scrollHeight;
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
  sel("stopBtn").disabled = false;
  activeRequestId = crypto.randomUUID().replace(/-/g, "");
  activeAbortController = new AbortController();

  const resMatch = val("resolution").match(/(\\d+)\\s*x\\s*(\\d+)/i);
  const w = resMatch ? parseInt(resMatch[1]) : 512;
  const h = resMatch ? parseInt(resMatch[2]) : 512;
  const profile = PROFILE_PRESETS[activeWorkflowProfile] || PROFILE_PRESETS.sdxl_default;

  const body = {
    request_id: activeRequestId,
    checkpoint: val("checkpoint"),
    workflow_profile: activeWorkflowProfile,
    model_family: profile.family,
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
    width: w, height: h,
    sampler: val("sampler"),
    scheduler: val("scheduler"),
    stop_at_clip_layer: parseInt(val("clip_skip")),
    vram: val("vram"),
    batch: Math.min(parseInt(val("batch")), 4),
  };

  currentRunLog = [];
  appendLog("Generacion iniciada");
  saveLastGeneration(buildGenerationSnapshot(body, latestCudaInfo, { status: "running" }));

  try {
    const resp = await fetch(API+"/api/generate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      signal: activeAbortController.signal,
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
          appendLog(data.message);
        } else if (data.type === "completed") {
          progressMsg.textContent = "Completado";
          progressBar.style.width = "100%";
          result.style.display = "block";
          const info = data.result;
          const imgs = info.images || [];
          if (imgs.length > 0) {
            const filename = imgs[0].path.replace(/\\\\/g, "/").split("/").pop();
            sel("resultImg").src = API+"/output/" + filename;
            sel("resultInfo").innerHTML =
              "Seed: " + imgs[0].seed + " | " + imgs[0].width + "x" + imgs[0].height + " | " +
              info.elapsed_seconds.toFixed(1) + "s" +
              (imgs.length > 1 ? " | " + imgs.length + " imagenes" : "");
          }
          loadGallery();
          appendLog("Generacion completada");
          saveLastGeneration(buildGenerationSnapshot(body, latestCudaInfo, {
            status: "completed", elapsed_seconds: info.elapsed_seconds, image_count: imgs.length,
            model_type: info.model_info?.model_type || "", model_family_loaded: info.model_info?.model_family || "",
            workflow_profile_loaded: info.model_info?.workflow_profile || "",
            result_info_html: sel("resultInfo").innerHTML, result_image_src: sel("resultImg").src,
          }));
        } else if (data.type === "error") {
          error.textContent = data.message;
          error.style.display = "block";
          appendLog("Error: " + data.message);
          saveLastGeneration(buildGenerationSnapshot(body, latestCudaInfo, {
            status: "error", result_info_html: "", result_image_src: "",
          }));
        }
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") {
      error.textContent = "Error de conexion: " + e.message;
      error.style.display = "block";
      appendLog("Error de conexion: " + e.message);
    }
  } finally {
    sel("genBtn").disabled = false;
    sel("stopBtn").disabled = true;
    activeRequestId = null;
    activeAbortController = null;
  }
});

document.getElementById("stopBtn").addEventListener("click", async () => {
  if (!activeRequestId) return;
  document.getElementById("stopBtn").disabled = true;
  document.getElementById("progressMsg").textContent = "Deteniendo...";
  appendLog("Stop solicitado");
  try {
    await fetch(API + "/api/stop/" + activeRequestId, { method: "POST" });
  } catch (e) {}
  if (activeAbortController) { activeAbortController.abort(); }
});

renderCudaStatus(INITIAL_CUDA_INFO);
loadOptions();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE.replace(
        "__INITIAL_CUDA_INFO__",
        json.dumps(_get_cuda_state_snapshot(), ensure_ascii=False),
    )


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


def _log_cuda_state() -> dict:
    import torch
    try:
        import importlib.util
        xformers_available = importlib.util.find_spec("xformers") is not None
    except Exception:
        xformers_available = False

    avail = torch.cuda.is_available()
    if avail:
        name = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        cuda_data = {
            "available": True,
            "device": name,
            "vram_total_gb": round(total / (1024**3), 2),
            "vram_free_gb": round(free / (1024**3), 2),
            "torch_version": torch.__version__,
            "torch_cuda_version": getattr(torch.version, "cuda", None),
            "xformers_available": xformers_available,
        }
        logger.info(
            "CUDA disponible: %s | VRAM libre %.2f / %.2f GB | torch=%s | torch_cuda=%s | xformers=%s",
            name, cuda_data["vram_free_gb"], cuda_data["vram_total_gb"],
            cuda_data["torch_version"], cuda_data["torch_cuda_version"], cuda_data["xformers_available"],
        )
        if not xformers_available:
            logger.warning("xFormers no esta instalado; fast usara el backend por defecto de PyTorch")
        return cuda_data

    cuda_data = {
        "available": False, "device": "CPU", "vram_total_gb": 0, "vram_free_gb": 0,
        "torch_version": torch.__version__, "torch_cuda_version": getattr(torch.version, "cuda", None),
        "xformers_available": xformers_available,
    }
    logger.warning("CUDA no disponible; usando CPU | torch=%s | torch_cuda=%s | xformers=%s",
        cuda_data["torch_version"], cuda_data["torch_cuda_version"], cuda_data["xformers_available"])
    return cuda_data


def _get_cuda_state_snapshot() -> dict:
    import torch
    try:
        import importlib.util
        xformers_available = importlib.util.find_spec("xformers") is not None
    except Exception:
        xformers_available = False

    avail = torch.cuda.is_available()
    if avail:
        name = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        return {
            "available": True, "device": name,
            "vram_total_gb": round(total / (1024**3), 2),
            "vram_free_gb": round(free / (1024**3), 2),
            "torch_version": torch.__version__,
            "torch_cuda_version": getattr(torch.version, "cuda", None),
            "xformers_available": xformers_available,
        }

    return {
        "available": False, "device": "CPU", "vram_total_gb": 0, "vram_free_gb": 0,
        "torch_version": torch.__version__, "torch_cuda_version": getattr(torch.version, "cuda", None),
        "xformers_available": xformers_available,
    }


def _log_generation_config(
    request_id: str,
    data: dict,
    gen_req: GenerateRequest,
    cuda_info: dict,
) -> None:
    def _short(text: object, limit: int = 180) -> str:
        value = "" if text is None else str(text)
        if len(value) <= limit:
            return value
        return value[: limit - 3] + "..."

    payload = {
        "request_id": request_id,
        "checkpoint": gen_req.model_path,
        "model_family": gen_req.model_family,
        "workflow_profile": gen_req.workflow_profile,
        "model_type": gen_req.model_type,
        "vram_profile": gen_req.vram_profile,
        "width": gen_req.width,
        "height": gen_req.height,
        "steps": gen_req.steps,
        "cfg_scale": gen_req.cfg_scale,
        "sampler": gen_req.sampler,
        "scheduler": gen_req.scheduler,
        "seed": gen_req.seed,
        "batch_size": gen_req.batch_size,
        "clip_skip": gen_req.clip_skip,
        "stop_at_clip_layer": gen_req.stop_at_clip_layer,
        "vae_path": gen_req.vae_path,
        "loras": [
            {"path": l.path, "weight": l.weight, "adapter_name": l.adapter_name}
            for l in gen_req.loras
        ],
        "manual_overrides": gen_req.manual_overrides,
        "cuda": cuda_info,
        "prompt_preview": _short(gen_req.prompt),
        "negative_preview": _short(gen_req.negative_prompt),
        "prompt_len": len(gen_req.prompt or ""),
        "negative_len": len(gen_req.negative_prompt or ""),
    }
    logger.info("Generation config: %s", json.dumps(payload, ensure_ascii=False, sort_keys=True))


@app.post("/api/generate")
async def generate(request: Request):
    data = await request.json()
    request_id = data.get("request_id") or uuid.uuid4().hex

    w = data.get("width", 512)
    h = data.get("height", 512)

    loras = []
    if data.get("lora1"):
        loras.append(LoraRequest(path=data["lora1"], weight=data.get("lora1w", 0.8)))
    if data.get("lora2"):
        loras.append(LoraRequest(path=data["lora2"], weight=data.get("lora2w", 0.4)))

    batch = min(data.get("batch", 1), 4)

    cancel_event = threading.Event()
    _cancel_flags[request_id] = cancel_event

    cuda_info = _log_cuda_state()

    gen_req = GenerateRequest(
        prompt=data["prompt"],
        negative_prompt=data.get("negative") or None,
        model_path=data["checkpoint"],
        model_family=data.get("model_family") or None,
        workflow_profile=data.get("workflow_profile") or None,
        vae_path=data.get("vae") or None,
        loras=loras,
        output_dir=str(OUTPUT_DIR),
        filename_prefix=request_id,
        width=w, height=h,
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

    _log_generation_config(request_id, data, gen_req, cuda_info)

    sse_queue: Queue[Optional[str]] = Queue()

    def progress_callback(step: int, total_steps: int, percent: float, message: str) -> None:
        if cancel_event.is_set():
            return
        if step in (0, total_steps - 1) or percent % 25 == 0:
            logger.info("Job %s progress %s/%s (%.1f%%)", request_id, step + 1, total_steps, percent)
        sse_queue.put(json.dumps({"type": "progress", "percent": percent, "message": message}))

    def run_generate():
        gen = get_generator()
        try:
            result = gen.generate(gen_req, on_progress=progress_callback)

            if cancel_event.is_set():
                logger.info("Job %s cancelled during generation", request_id)
                sse_queue.put(json.dumps({"type": "error", "message": "Generacion cancelada"}))
                return

            model_info = result.model_info if result else {}
            logger.info(
                "Job %s completed | elapsed=%.2fs | model_type=%s | family=%s | workflow=%s | images=%s",
                request_id, result.elapsed_seconds if result else 0.0,
                model_info.get("model_type"), model_info.get("model_family"),
                model_info.get("workflow_profile"), len(result.images) if result else 0,
            )
            result_data = {
                "type": "completed",
                "result": {
                    "images": [
                        {"path": img.path, "seed": img.seed, "width": img.width, "height": img.height, "metadata": img.metadata}
                        for img in result.images
                    ],
                    "elapsed_seconds": result.elapsed_seconds,
                    "model_info": model_info,
                },
            }
            sse_queue.put(json.dumps(result_data))
        except Exception as e:
            logger.exception("Job %s failed", request_id)
            sse_queue.put(json.dumps({"type": "error", "message": str(e)}))
        finally:
            sse_queue.put(None)
            _cancel_flags.pop(request_id, None)

    thread = threading.Thread(target=run_generate, daemon=True)
    thread.start()

    async def event_stream():
        import asyncio
        loop = asyncio.get_event_loop()
        while True:
            try:
                item = await loop.run_in_executor(None, lambda: sse_queue.get(timeout=0.5))
            except Exception:
                if not thread.is_alive():
                    break
                continue

            if item is None:
                break
            yield f"data: {item}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/stop/{request_id}")
async def stop_generation(request_id: str):
    cancel_event = _cancel_flags.get(request_id)
    if cancel_event is None:
        logger.info("Stop requested for %s but no active job was found", request_id)
        return JSONResponse({"ok": False, "message": "No active generation for request_id"}, status_code=404)
    cancel_event.set()
    logger.info("Stop requested for %s | cancel flag set", request_id)
    return {"ok": True, "request_id": request_id}


if __name__ == "__main__":
    import asyncio
    import webbrowser
    print("Abriendo http://localhost:8000 ...")
    webbrowser.open("http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
