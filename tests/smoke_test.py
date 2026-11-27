import io, numpy as np, soundfile as sf
from fastapi.testclient import TestClient
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from main import app
c = TestClient(app)

def wav(sr=22050, sec=3, ch=1, f=440):
    t = np.arange(int(sr*sec))/sr
    y = 0.5*np.sin(2*np.pi*f*t) + 0.02*np.random.randn(len(t))
    y = np.stack([y]*ch, axis=1) if ch>1 else y
    b = io.BytesIO(); sf.write(b, y, sr, format="WAV"); return b.getvalue()

A = wav(); S = wav(sr=44100, ch=2, f=330)
def post(path, files, data=None):
    r = c.post(path, files=files, data=data or {})
    return r
def info(r):
    d, sr = sf.read(io.BytesIO(r.content), always_2d=True); return d.shape, sr

print(c.get("/api/capabilities").json())
tests = {
 "volume": {"gain": "1.5"}, "normalize": {"target_db": "-3"}, "trim": {"start_seconds": "0.5", "end_seconds": "2"},
 "fade": {"fade_in": "1", "fade_out": "1"}, "reverse": {}, "speed": {"speed": "1.5", "speed_mode": "pitch"},
 "speed2": {"speed": "1.5", "speed_mode": "stretch"}, "noise_reduction": {"noise_strength": "0.8"},
 "spectral_filter": {}, "chord": {"chord": "A-minor", "chord_level": "0.2"}, "export": {"output_format": "flac"},
}
for name, d in tests.items():
    op = "speed" if name == "speed2" else name
    r = post("/api/process", {"file": ("t.wav", S, "audio/wav")}, {"operation": op, **d})
    print(name, r.status_code, info(r) if r.status_code == 200 else r.text[:120])
r = post("/api/process", {"file": ("t.wav", A, "audio/wav")}, {"operation": "trim", "start_seconds": "5", "end_seconds": "2"}); print("bad trim", r.status_code, r.json())
r = post("/api/process", {"file": ("اختبار.wav", A, "audio/wav")}, {"operation": "reverse"}); print("arabic name", r.status_code, r.headers["content-disposition"])
r = post("/api/mix", {"file_a": ("a.wav", A, "audio/wav"), "file_b": ("b.wav", S, "audio/wav")}, {"volume_a": "0.7", "volume_b": "0.3"}); print("mix", r.status_code, info(r))
r = post("/api/merge", {"file_a": ("a.wav", A, "audio/wav"), "file_b": ("b.wav", S, "audio/wav")}); print("merge", r.status_code, info(r))
r = post("/api/analyze", {"file": ("a.wav", A, "audio/wav")}); d = r.json(); d["centroid_curve"] = len(d["centroid_curve"]); print("analyze", r.status_code, d)
r = post("/api/transcribe", {"file": ("a.wav", A, "audio/wav")}); print("transcribe", r.status_code, r.text[:100])
r = post("/api/process", {"file": ("x.txt", b"hi", "text/plain")}); print("bad ext", r.status_code)
r = post("/api/process", {"file": ("x.wav", b"notaudio", "audio/wav")}); print("corrupt", r.status_code, r.json())
