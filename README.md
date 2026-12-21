# LingoDub Studio — Full-Stack Starter (FastAPI + FFmpeg + Whisper + TTS)

This starter kit connects your **LingoDub Studio** responsive frontend (mobile & laptop) to a real Python backend capable of chunked unlimited-length video processing, YouTube/web URL downloads, automatic transcription, translation, neural TTS voice dubbing, MP4 muxing, and separate **Gallery** / **Private Vault** storage.

## 1. Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
cp backend/.env.example .env
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Open:
- App UI: `http://localhost:8000`
- Interactive API docs: `http://localhost:8000/docs`

## 2. Optional Production Engines

Install these system/Python packages to enable full end-to-end processing:
- **FFmpeg** (required for chunk splitting & dubbed MP4 merging)
- **`faster-whisper`** (automatic speech-to-text in any language)
- **`deep-translator`** or your **Gemini API key** (live multi-language translation)
- **`edge-tts`** (free neural voices for Tamil, Hindi, English, Spanish, French, etc.)
- **`yt-dlp`** (fetching YouTube and online web video links)

```bash
pip install faster-whisper edge-tts yt-dlp deep-translator
```

## 3. Key Endpoints

- `POST /api/jobs` — Upload a video/audio file or submit a YouTube/web URL (`source_lang`, `target_lang`, `chunk_minutes`).
- `GET /api/jobs/{job_id}` — Poll live progress, chunk count, translated cues, and `ready` status.
- `GET /api/jobs/{job_id}/download/{asset}` — Download `video`, `srt`, `vtt`, `audio`, or `recap`.
- `POST /api/recap` — Generate Short / Medium / Detailed recap in any language.
- `POST /api/tts` — Synthesize neural MP3 speech for any script.
- `POST /api/save` — Save finished output into `gallery` or `vault` folders separately.
- `GET /api/files/{destination}` — List saved items in `gallery` or `vault`.
