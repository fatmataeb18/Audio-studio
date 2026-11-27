"""Audio Studio backend: FastAPI wrapper around audio_engine.py."""
from __future__ import annotations

import importlib.util
import io
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

import audio_engine as engine

APP_NAME = "Audio Studio"
BASE_DIR = Path(__file__).resolve().parent
MAX_FILE_MB = int(os.environ.get("MAX_FILE_MB", "200"))
MAX_FILE_SIZE = MAX_FILE_MB * 1024 * 1024
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm", ".aac", ".opus"}
OUTPUT_FORMATS = {  # name: (soundfile format, subtype, mime type)
    "wav": ("WAV", "PCM_16", "audio/wav"),
    "flac": ("FLAC", "PCM_16", "audio/flac"),
    "ogg": ("OGG", "VORBIS", "audio/ogg"),
}

app = FastAPI(title=APP_NAME, version="1.0.0")
# Development setup. For deployment, replace "*" with your real site origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)


# ---------------------------------------------------------------- pages
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "static" / "index.html", media_type="text/html")


@app.get("/health")
def health():
    return {"status": "ok", "service": APP_NAME}


@app.get("/api/capabilities")
def capabilities():
    has = lambda name: importlib.util.find_spec(name) is not None
    return {
        "noise_reduction": has("noisereduce"),
        "transcription": has("whisper"),
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "max_file_mb": MAX_FILE_MB,
    }


# ---------------------------------------------------------------- io helpers
def decode_audio(raw: bytes, filename: str | None) -> tuple[np.ndarray, int]:
    """Decode bytes to float32 (channels, samples). Tries soundfile, then librosa, then ffmpeg."""
    suffix = Path(filename or "audio.wav").suffix.lower() or ".wav"
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(ALLOWED_EXTENSIONS))}")
    if not raw:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(raw) > MAX_FILE_SIZE:
        raise HTTPException(413, f"File is larger than {MAX_FILE_MB} MB.")

    try:  # fast path: wav / flac / ogg / mp3 (libsndfile)
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        return np.ascontiguousarray(data.T), int(sr)
    except Exception:
        pass

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"input{suffix}"
        src.write_bytes(raw)
        try:
            y, sr = librosa.load(str(src), sr=None, mono=False)
            y = np.asarray(y, dtype=np.float32)
            return (y[np.newaxis, :] if y.ndim == 1 else y), int(sr)
        except Exception:
            pass
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:  # m4a / aac / webm recordings usually need this
            dst = Path(tmp) / "converted.wav"
            result = subprocess.run([ffmpeg, "-y", "-i", str(src), str(dst)], capture_output=True)
            if result.returncode == 0 and dst.exists():
                data, sr = sf.read(str(dst), dtype="float32", always_2d=True)
                return np.ascontiguousarray(data.T), int(sr)
    raise HTTPException(400, "Could not decode this file. Install FFmpeg for MP3/M4A/WebM support, or upload a WAV.")


async def load_upload(file: UploadFile) -> tuple[np.ndarray, int]:
    raw = await file.read()
    return await run_in_threadpool(decode_audio, raw, file.filename)


def encode_audio(audio: np.ndarray, sr: int, fmt: str) -> tuple[io.BytesIO, str, str]:
    fmt = fmt.lower()
    if fmt not in OUTPUT_FORMATS:
        raise HTTPException(400, f"Unknown output format. Use: {', '.join(OUTPUT_FORMATS)}")
    sf_format, subtype, mime = OUTPUT_FORMATS[fmt]
    out = io.BytesIO()
    sf.write(out, np.clip(audio, -1.0, 1.0).T, sr, format=sf_format, subtype=subtype)
    out.seek(0)
    return out, mime, fmt


def audio_response(audio: np.ndarray, sr: int, fmt: str, stem: str, suffix: str) -> StreamingResponse:
    data, mime, ext = encode_audio(audio, sr, fmt)
    name = f"{stem}_{suffix}.{ext}"
    ascii_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or f"audio.{ext}"
    # filename* carries non-English (e.g. Arabic) names safely; plain filename is the ASCII fallback.
    disposition = f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name)}"
    return StreamingResponse(data, media_type=mime, headers={"Content-Disposition": disposition})


def run_engine(fn, *args):
    """Run an engine function in a worker thread and translate its errors into HTTP errors."""
    def job():
        try:
            return fn(*args)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except ImportError as exc:
            package = {"whisper": "openai-whisper"}.get(exc.name, exc.name)
            raise HTTPException(501, f"Missing dependency '{package}'. Run: pip install {package}") from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(500, f"Processing failed: {exc}") from exc
    return run_in_threadpool(job)


# ---------------------------------------------------------------- single-file operations
@app.post("/api/process")
async def process_endpoint(
    file: UploadFile = File(...),
    operation: str = Form("normalize"),
    output_format: str = Form("wav"),
    start_seconds: float = Form(0.0),
    end_seconds: Optional[float] = Form(None),
    target_db: float = Form(-1.0),
    noise_strength: float = Form(0.8),
    gain: float = Form(1.0),
    fade_in: float = Form(0.0),
    fade_out: float = Form(0.0),
    speed: float = Form(1.0),
    speed_mode: str = Form("pitch"),  # "pitch" = speed+pitch together, "stretch" = keep pitch
    chord: str = Form("C-major"),
    chord_level: float = Form(0.15),
):
    audio, sr = await load_upload(file)
    op = operation.strip().lower()

    ops = {
        "export": lambda: audio,
        "volume": lambda: engine.change_volume(audio, gain),
        "normalize": lambda: engine.normalize_peak(audio, target_db),
        "trim": lambda: engine.trim(audio, sr, start_seconds, end_seconds),
        "fade": lambda: engine.fade(audio, sr, fade_in, fade_out),
        "reverse": lambda: engine.reverse(audio),
        "speed": lambda: engine.change_speed(audio, sr, speed, speed_mode == "stretch"),
        "noise_reduction": lambda: engine.noise_reduce(audio, sr, noise_strength),
        "spectral_filter": lambda: engine.spectral_filter(audio, sr),
        "chord": lambda: engine.add_background_chord(audio, sr, chord, chord_level),
    }
    if op not in ops:
        raise HTTPException(400, f"Unknown operation '{operation}'. Use one of: {', '.join(ops)}")

    result = await run_engine(ops[op])
    return audio_response(result, sr, output_format, Path(file.filename or "audio").stem, op)


# ---------------------------------------------------------------- two-file operations
async def load_pair(file_a: UploadFile, file_b: UploadFile):
    a, sr_a = await load_upload(file_a)
    b, sr_b = await load_upload(file_b)
    b = await run_engine(engine.resample, b, sr_b, sr_a)  # second file follows the first one's sample rate
    return a, b, sr_a


@app.post("/api/mix")
async def mix_endpoint(
    file_a: UploadFile = File(...),
    file_b: UploadFile = File(...),
    volume_a: float = Form(0.7),
    volume_b: float = Form(0.3),
    output_format: str = Form("wav"),
):
    a, b, sr = await load_pair(file_a, file_b)
    result = await run_engine(engine.mix, a, b, volume_a, volume_b)
    return audio_response(result, sr, output_format, Path(file_a.filename or "audio").stem, "mixed")


@app.post("/api/merge")
async def merge_endpoint(
    file_a: UploadFile = File(...),
    file_b: UploadFile = File(...),
    output_format: str = Form("wav"),
):
    a, b, sr = await load_pair(file_a, file_b)
    result = await run_engine(engine.merge, a, b)
    return audio_response(result, sr, output_format, Path(file_a.filename or "audio").stem, "merged")


# ---------------------------------------------------------------- analysis
@app.post("/api/analyze")
async def analyze_endpoint(file: UploadFile = File(...)):
    audio, sr = await load_upload(file)
    return await run_engine(engine.analyze, audio, sr)


_whisper_models: dict = {}


def transcribe(audio: np.ndarray, sr: int, language: str | None, model_name: str) -> dict:
    import whisper  # optional: pip install -r requirements-whisper.txt
    if model_name not in _whisper_models:
        _whisper_models[model_name] = whisper.load_model(model_name)
    # Whisper accepts a 16 kHz mono array directly, so FFmpeg is not required here.
    y = librosa.resample(engine.to_mono(audio), orig_sr=sr, target_sr=16000).astype(np.float32)
    result = _whisper_models[model_name].transcribe(y, language=language or None, fp16=False)
    return {
        "text": result["text"].strip(),
        "language": result.get("language"),
        "segments": [
            {"start": round(s["start"], 2), "end": round(s["end"], 2), "text": s["text"].strip()}
            for s in result.get("segments", [])
        ],
    }


@app.post("/api/transcribe")
async def transcribe_endpoint(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),  # "ar", "en", ... or empty for auto-detect
    model: str = Form("base"),
):
    if model not in {"tiny", "base", "small"}:
        raise HTTPException(400, "model must be tiny, base or small.")
    audio, sr = await load_upload(file)
    return await run_engine(transcribe, audio, sr, (language or "").strip() or None, model)
