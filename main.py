import asyncio
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from backend.pipeline import generate_recap, run_job_pipeline, synthesize_voice, translate_text

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = Path(os.getenv("WORK_DIR", str(BASE_DIR / "storage" / "jobs")))
GALLERY_DIR = Path(os.getenv("GALLERY_DIR", str(BASE_DIR / "storage" / "gallery")))
VAULT_DIR = Path(os.getenv("VAULT_DIR", str(BASE_DIR / "storage" / "private_vault")))
FRONTEND_HTML = BASE_DIR / "frontend" / "lingodub_studio.html"

for d in (WORK_DIR, GALLERY_DIR, VAULT_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="LingoDub Studio Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: Dict[str, Dict[str, Any]] = {}


class RecapRequest(BaseModel):
    cues: list
    target_lang: str = "ta"
    length: str = "medium"


class TTSRequest(BaseModel):
    text: str
    target_lang: str = "ta"


class SaveRequest(BaseModel):
    job_id: str
    destination: str  # "gallery" or "vault"


@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    if FRONTEND_HTML.exists():
        return FRONTEND_HTML.read_text(encoding="utf-8")
    return "<h1>LingoDub Studio backend running. Open /docs for API endpoints.</h1>"


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "yt_dlp": shutil.which("yt-dlp") is not None,
        "jobs_count": len(JOBS),
    }


@app.post("/api/jobs")
async def create_job(
    source_lang: str = Form("auto"),
    target_lang: str = Form("ta"),
    chunk_minutes: int = Form(10),
    url: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    if not file and not url:
        raise HTTPException(status_code=400, detail="Upload a video/audio file or provide a URL.")

    job_id = str(uuid.uuid4())[:8]
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    if file:
        dest = job_dir / "input.mp4"
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)

    job: Dict[str, Any] = {
        "id": job_id,
        "filename": file.filename if file else (url or "remote-video"),
        "url": url,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "chunk_minutes": chunk_minutes,
        "status": "queued",
        "step": "Queued",
        "progress": 0,
        "notes": [],
        "cues": [],
    }
    JOBS[job_id] = job
    asyncio.create_task(run_job_pipeline(job, job_dir))
    return job


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]


@app.get("/api/jobs/{job_id}/download/{asset}")
def download_asset(job_id: str, asset: str):
    job_dir = WORK_DIR / job_id
    mapping = {
        "video": ("output.mp4", "video/mp4"),
        "srt": ("output.srt", "text/plain"),
        "vtt": ("output.vtt", "text/vtt"),
        "audio": ("dubbed_audio.mp3", "audio/mpeg"),
        "recap": ("recap.txt", "text/plain"),
    }
    if asset not in mapping:
        raise HTTPException(status_code=400, detail="Unsupported asset type")
    fname, media_type = mapping[asset]
    path = job_dir / fname
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{fname} not generated yet")
    return FileResponse(path, media_type=media_type, filename=f"lingodub-{job_id}-{fname}")


@app.post("/api/recap")
def create_recap(req: RecapRequest):
    translated = [
        {**c, "translated": translate_text(c.get("text", ""), req.target_lang)}
        for c in req.cues
    ]
    return {"target_lang": req.target_lang, "recap": generate_recap(translated, req.length, req.target_lang)}


@app.post("/api/tts")
async def create_tts(req: TTSRequest):
    out_id = str(uuid.uuid4())[:8]
    out_path = WORK_DIR / f"tts-{out_id}.mp3"
    ok = await synthesize_voice(req.text, req.target_lang, out_path)
    if not ok:
        raise HTTPException(status_code=501, detail="Install edge-tts (pip install edge-tts) to synthesize MP3 audio.")
    return FileResponse(out_path, media_type="audio/mpeg", filename=f"lingodub-tts-{req.target_lang}.mp3")


@app.post("/api/save")
def save_destination(req: SaveRequest):
    job_dir = WORK_DIR / req.job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    target_root = GALLERY_DIR if req.destination == "gallery" else VAULT_DIR
    dest_dir = target_root / req.job_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("output.mp4", "output.srt", "output.vtt", "dubbed_audio.mp3", "recap.txt"):
        src = job_dir / fname
        if src.exists():
            shutil.copy2(src, dest_dir / fname)
    return {"saved_to": req.destination, "path": str(dest_dir)}


@app.get("/api/files/{destination}")
def list_saved_files(destination: str):
    if destination not in ("gallery", "vault"):
        raise HTTPException(status_code=400, detail="Use 'gallery' or 'vault'")
    root = GALLERY_DIR if destination == "gallery" else VAULT_DIR
    items = []
    for d in sorted(root.iterdir()):
        if d.is_dir():
            items.append({"id": d.name, "files": [f.name for f in d.iterdir() if f.is_file()]})
    return {"destination": destination, "items": items}
