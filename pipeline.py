import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List


def fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3_600_000
    m = (ms_total % 3_600_000) // 60_000
    s = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(cues: List[Dict[str, Any]], use_translated: bool = True) -> str:
    blocks = []
    for i, c in enumerate(cues, 1):
        text = c.get("translated") if use_translated and c.get("translated") else c.get("text", "")
        blocks.append(f"{i}\n{fmt_srt_time(c['start'])} --> {fmt_srt_time(c['end'])}\n{text}\n")
    return "\n".join(blocks)


def build_vtt(cues: List[Dict[str, Any]], use_translated: bool = True) -> str:
    lines = ["WEBVTT", ""]
    for c in cues:
        t1 = fmt_srt_time(c["start"]).replace(",", ".")
        t2 = fmt_srt_time(c["end"]).replace(",", ".")
        text = c.get("translated") if use_translated and c.get("translated") else c.get("text", "")
        lines.append(f"{t1} --> {t2}\n{text}\n")
    return "\n".join(lines)


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def probe_duration(media_path: Path) -> float:
    if not shutil.which("ffprobe") or not media_path.exists():
        return 30.0
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(media_path)
            ],
            text=True,
        ).strip()
        return max(1.0, float(out))
    except Exception:
        return 30.0


def split_into_chunks(media_path: Path, chunks_dir: Path, chunk_minutes: int = 10) -> List[Path]:
    """Splits unlimited-length videos into manageable MP4 segments via FFmpeg."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    if not ffmpeg_available() or not media_path.exists():
        return [media_path]
    seg_sec = max(60, int(chunk_minutes) * 60)
    pattern = str(chunks_dir / "chunk_%04d.mp4")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(media_path),
            "-c", "copy", "-map", "0", "-segment_time", str(seg_sec),
            "-f", "segment", "-reset_timestamps", "1", pattern
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return sorted(chunks_dir.glob("chunk_*.mp4"))


def download_remote_video(url: str, output_path: Path) -> bool:
    """Downloads YouTube / online web videos when yt-dlp is installed."""
    if not shutil.which("yt-dlp"):
        return False
    try:
        subprocess.run(
            ["yt-dlp", "-f", "mp4/best", "-o", str(output_path), url],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return output_path.exists()
    except Exception:
        return False


def transcribe_chunk(chunk_path: Path, source_lang: str) -> List[Dict[str, Any]]:
    """Uses faster-whisper if installed, otherwise returns a clean demo transcript."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
        model = WhisperModel("base", device="cpu", compute_type="int8")
        lang_arg = None if source_lang == "auto" else source_lang
        segments, _ = model.transcribe(str(chunk_path), language=lang_arg)
        return [
            {"start": float(seg.start), "end": float(seg.end), "text": seg.text.strip()}
            for seg in segments if seg.text.strip()
        ]
    except Exception:
        return [
            {"start": 0.0, "end": 5.5, "text": f"Transcribed audio segment from {chunk_path.name}."},
            {"start": 5.5, "end": 12.0, "text": "Install faster-whisper for live speech-to-text recognition."},
        ]


def translate_text(text: str, target_lang: str) -> str:
    """Uses deep-translator if installed; wire Gemini/Google Translate API here."""
    try:
        from deep_translator import GoogleTranslator  # type: ignore
        return GoogleTranslator(source="auto", target=target_lang).translate(text)
    except Exception:
        return f"[{target_lang.upper()}] {text}"


async def synthesize_voice(text: str, target_lang: str, output_audio: Path) -> bool:
    """Uses edge-tts for natural neural speech when installed."""
    voice_map = {
        "en": "en-US-AriaNeural",
        "ta": "ta-IN-PallaviNeural",
        "hi": "hi-IN-SwaraNeural",
        "te": "te-IN-ShrutiNeural",
        "ml": "ml-IN-SobhanaNeural",
        "kn": "kn-IN-SapnaNeural",
        "es": "es-ES-ElviraNeural",
        "fr": "fr-FR-DeniseNeural",
        "de": "de-DE-KatjaNeural",
        "ja": "ja-JP-NanamiNeural",
        "ko": "ko-KR-SunHiNeural",
        "ar": "ar-SA-ZariyahNeural",
        "pt": "pt-BR-FranciscaNeural",
        "zh": "zh-CN-XiaoxiaoNeural",
    }
    try:
        import edge_tts  # type: ignore
        voice = voice_map.get(target_lang, "en-US-AriaNeural")
        comm = edge_tts.Communicate(text, voice)
        await comm.save(str(output_audio))
        return output_audio.exists()
    except Exception:
        return False


def mux_dubbed_video(source_video: Path, dub_audio: Path, srt_path: Path, output_mp4: Path) -> bool:
    """Merges original video + dubbed audio track + soft subtitles into a single MP4."""
    if not ffmpeg_available() or not source_video.exists():
        return False
    cmd = ["ffmpeg", "-y", "-i", str(source_video)]
    if dub_audio.exists():
        cmd += ["-i", str(dub_audio), "-map", "0:v:0", "-map", "1:a:0"]
    else:
        cmd += ["-map", "0:v:0", "-map", "0:a?"]
    if srt_path.exists():
        cmd += ["-i", str(srt_path), "-map", "2:0", "-c:s", "mov_text"]
    cmd += ["-c:v", "copy", "-c:a", "aac", "-shortest", str(output_mp4)]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return output_mp4.exists()
    except Exception:
        return False


def generate_recap(cues: List[Dict[str, Any]], length: str, target_lang: str) -> str:
    if not cues:
        return f"[{target_lang.upper()}] No transcript cues available."
    if length == "short":
        return f"{cues[0].get('translated', cues[0].get('text', ''))} {cues[-1].get('translated', '')}".strip()
    if length == "medium":
        return "\n".join(f"- [{c['start']:.1f}s] {c.get('translated', c.get('text', ''))}" for c in cues[:5])
    return "\n".join(f"{i+1}. [{c['start']:.1f}s-{c['end']:.1f}s] {c.get('translated', c.get('text', ''))}" for i, c in enumerate(cues))


async def run_job_pipeline(job: Dict[str, Any], job_dir: Path) -> None:
    try:
        job["status"] = "processing"
        job["step"] = "Analyzing video & extracting audio"
        job["progress"] = 10

        input_path = job_dir / "input.mp4"
        if job.get("url") and not input_path.exists():
            downloaded = download_remote_video(job["url"], input_path)
            if not downloaded:
                job["notes"].append("Install yt-dlp to automatically fetch remote YouTube/web videos.")

        duration = probe_duration(input_path) if input_path.exists() else 30.0
        job["duration"] = duration
        chunk_minutes = int(job.get("chunk_minutes", 10))
        chunks = split_into_chunks(input_path, job_dir / "chunks", chunk_minutes) if input_path.exists() else [input_path]
        job["chunk_count"] = len(chunks)
        job["progress"] = 25

        job["step"] = "Transcribing & translating subtitles"
        all_cues: List[Dict[str, Any]] = []
        offset = 0.0
        for idx, ch in enumerate(chunks, 1):
            cues = transcribe_chunk(ch, job.get("source_lang", "auto"))
            for c in cues:
                c["start"] = round(c["start"] + offset, 2)
                c["end"] = round(c["end"] + offset, 2)
                c["translated"] = translate_text(c["text"], job["target_lang"])
                all_cues.append(c)
            offset += probe_duration(ch) if ch.exists() else 12.0
            job["progress"] = min(65, 25 + int((idx / max(1, len(chunks))) * 40))

        srt_path = job_dir / "output.srt"
        vtt_path = job_dir / "output.vtt"
        recap_path = job_dir / "recap.txt"
        srt_path.write_text(build_srt(all_cues), encoding="utf-8")
        vtt_path.write_text(build_vtt(all_cues), encoding="utf-8")
        recap_path.write_text(generate_recap(all_cues, "medium", job["target_lang"]), encoding="utf-8")
        job["cues"] = all_cues

        job["step"] = "Generating dubbed voice track"
        job["progress"] = 75
        full_script = " ".join(c.get("translated", "") for c in all_cues).strip()
        dub_audio = job_dir / "dubbed_audio.mp3"
        has_tts = await synthesize_voice(full_script, job["target_lang"], dub_audio)
        if not has_tts:
            job["notes"].append("Install edge-tts for neural MP3 voice dubbing output.")

        job["step"] = "Merging final video & subtitles"
        job["progress"] = 90
        output_mp4 = job_dir / "output.mp4"
        if input_path.exists():
            muxed = mux_dubbed_video(input_path, dub_audio, srt_path, output_mp4)
            if not muxed:
                shutil.copy2(input_path, output_mp4)

        (job_dir / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
        job["progress"] = 100
        job["status"] = "ready"
        job["step"] = "Ready to watch"
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["step"] = "Processing failed"
