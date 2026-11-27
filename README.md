# Audio Studio

Browser-based audio editor with a Python (FastAPI + librosa) backend.
Open the site, drop in a recording, edit it, download the result.

## Run it

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```

`run.py` starts the server and opens http://127.0.0.1:8000/ in your browser.
(Manual alternative: `uvicorn main:app --reload`.)
On macOS/Linux, activate with `source .venv/bin/activate`.

### Optional extras

- **FFmpeg**: needed for M4A / AAC / WebM files. MP3, WAV, FLAC and OGG work without it.
- **Transcribe tab**: `pip install -r requirements-whisper.txt` (large download), then restart.

## What it can do

| Tab | Features |
|---|---|
| Levels | Volume (live preview), Normalize, Fade in / out |
| Time | Trim to selection, Speed (with or without pitch change), Reverse |
| Clean up | Noise reduction, Spectral filter (experimental) |
| Combine | Merge two files, Mix two files, Background chord |
| Analyze | Peak / level / clipping / brightness, Transcribe (Whisper) |

Also: real waveform, drag to select a range, play selection / loop, full edit history
with Undo and Redo (Ctrl+Z), export as WAV, FLAC or OGG.

## Project layout

```
main.py              API routes (FastAPI)
audio_engine.py      all audio processing, ported from the Colab notebook
run.py               starts the server and opens the browser
static/index.html    the whole frontend
tests/smoke_test.py  calls every endpoint (pip install httpx, then python tests/smoke_test.py)
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/process` | one file + `operation`: `volume`, `normalize`, `trim`, `fade`, `reverse`, `speed`, `noise_reduction`, `spectral_filter`, `chord`, `export` |
| `POST /api/mix` | `file_a`, `file_b`, `volume_a`, `volume_b` |
| `POST /api/merge` | `file_a`, `file_b` |
| `POST /api/analyze` | levels and brightness as JSON |
| `POST /api/transcribe` | text and timed segments |
| `GET /api/capabilities` | which optional features are installed |
| `GET /docs` | interactive API page |

Maximum upload size is 200 MB (change it with the `MAX_FILE_MB` environment variable).

## Before deploying

`main.py` allows requests from any origin (`allow_origins=["*"]`). Replace it with your real site address.
