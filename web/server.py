#!/usr/bin/env python3
"""Web server for the Hausa crop assistant. Standard library only: the models run
through libhie.so (the C interface). Use --mock to try the page without models.

  python3 web/server.py --lib target/release/libhie.so --models models --port 8000
"""
import argparse
import ctypes as C
import io
import json
import math
import os
import struct
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BODY = 20 * 1024 * 1024
MAX_AUDIO_BYTES = 16000 * 2 * 30  # 30 seconds of 16 kHz 16-bit audio
MAX_TEXT = 500


def wav_bytes(samples_le16, rate):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(samples_le16)
    return buf.getvalue()


class Engine:
    """The three models through libhie.so. Calls are serialized with a lock."""

    def __init__(self, lib_path, models, threads, crop_ms=None):
        self.lock = threading.Lock()
        lib = C.CDLL(lib_path)
        lib.hie_last_error.restype = C.c_char_p
        for name in ("hie_crop_open", "hie_asr_open", "hie_tts_open"):
            getattr(lib, name).restype = C.c_void_p
        lib.hie_crop_label.restype = C.c_char_p
        lib.hie_crop_label.argtypes = [C.c_void_p, C.c_int]
        lib.hie_crop_class_count.argtypes = [C.c_void_p]
        lib.hie_crop_classify.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_int, C.POINTER(C.c_float), C.c_int]
        lib.hie_asr_transcribe.argtypes = [C.c_void_p, C.POINTER(C.c_int16), C.c_int, C.c_char_p, C.c_int]
        lib.hie_tts_synth.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_int, C.c_float, C.c_int]
        lib.hie_tts_audio.restype = C.POINTER(C.c_int16)
        lib.hie_tts_audio.argtypes = [C.c_void_p]
        self.lib = lib
        p = lambda *a: os.path.join(models, *a)
        self.crop = lib.hie_crop_open(p("crop.hie").encode(), threads) if os.path.exists(p("crop.hie")) else None
        self.asr = (lib.hie_asr_open(p("asr.hpk").encode(), p("asr_vocab.txt").encode(), threads)
                    if os.path.exists(p("asr.hpk")) else None)
        self.tts = lib.hie_tts_open(p("tts").encode(), threads) if os.path.isdir(p("tts")) else None
        # optional: run the crop model with Huawei MindSpore Lite (a .ms file) instead
        self.ms = None
        if crop_ms:
            import numpy as np
            import mindspore_lite as mslite
            ctx = mslite.Context()
            ctx.target = ["cpu"]
            ctx.cpu.thread_num = threads
            self.ms = mslite.Model()
            self.ms.build_from_file(crop_ms, mslite.ModelType.MINDIR_LITE, ctx)
            self.np = np

    def error(self):
        return self.lib.hie_last_error().decode(errors="replace")

    def health(self):
        return {"crop": bool(self.crop) or bool(self.ms), "asr": bool(self.asr), "tts": bool(self.tts),
                "crop_backend": "mindspore-lite" if self.ms else "hie"}

    def classify_ms(self, rgb, w, h, top):
        np = self.np
        if (w, h) != (224, 224):
            raise ValueError("the MindSpore Lite model needs a 224x224 image")
        x = np.frombuffer(rgb, np.uint8).reshape(h, w, 3).astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        inp = self.ms.get_inputs()[0]
        if list(inp.shape)[-1] != 3:  # model expects NCHW
            x = x.transpose(2, 0, 1)
        inp.set_data_from_numpy(np.ascontiguousarray(x[None], dtype=np.float32))
        logits = self.ms.predict([inp])[0].get_data_to_numpy().reshape(-1)
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        order = np.argsort(-probs)[:top]
        label = (lambda i: self.lib.hie_crop_label(self.crop, int(i)).decode()) if self.crop else str
        return [(label(i), float(probs[i])) for i in order]

    def classify(self, rgb, w, h, top=3):
        if self.ms:
            with self.lock:
                return self.classify_ms(rgb, w, h, top)
        if not self.crop:
            raise RuntimeError("crop model is not loaded")
        n = self.lib.hie_crop_class_count(self.crop)
        out = (C.c_float * n)()
        with self.lock:
            r = self.lib.hie_crop_classify(self.crop, rgb, w, h, out, n)
        if r != n:
            raise RuntimeError(self.error())
        order = sorted(range(n), key=lambda i: -out[i])[:top]
        return [(self.lib.hie_crop_label(self.crop, i).decode(), float(out[i])) for i in order]

    def transcribe(self, pcm):
        if not self.asr:
            raise RuntimeError("speech recognition is not loaded")
        n = len(pcm) // 2
        if n < 1100:
            raise ValueError("recording is too short")
        samples = (C.c_int16 * n).from_buffer_copy(pcm[: n * 2])
        buf = C.create_string_buffer(4096)
        with self.lock:
            r = self.lib.hie_asr_transcribe(self.asr, samples, n, buf, len(buf))
        if r < 0:
            raise RuntimeError(self.error())
        return buf.value.decode("utf-8", errors="replace")

    def speak(self, text, steps=3):
        if not self.tts:
            raise RuntimeError("speech synthesis is not loaded")
        with self.lock:
            n = self.lib.hie_tts_synth(self.tts, text.encode("utf-8"), -1, steps, 1.0, 0)
            if n <= 0:
                raise RuntimeError(self.error())
            samples = C.cast(self.lib.hie_tts_audio(self.tts), C.POINTER(C.c_int16 * n)).contents
            return wav_bytes(bytes(samples), self.lib.hie_tts_sample_rate())


class Mock:
    """Stand-in with canned answers, for trying the page."""

    def health(self):
        return {"crop": True, "asr": True, "tts": True, "mock": True}

    def classify(self, rgb, w, h, top=3):
        return [("banana__black_sigatoka", 0.91), ("banana__healthy", 0.06), ("rice__blast", 0.03)][:top]

    def transcribe(self, pcm):
        return "sannu (mock transcript, %.1f s of audio)" % (len(pcm) / 32000)

    def speak(self, text, steps=3):
        rate = 22050
        data = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate))) for i in range(rate))
        return wav_bytes(data, rate)


def make_handler(engine, advice):
    class Handler(BaseHTTPRequestHandler):
        server_version = "hie-web"

        def log_message(self, fmt, *args):
            print("%s %s" % (self.address_string(), fmt % args), flush=True)

        def send_bytes(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, obj, code=200):
            self.send_bytes(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", code)

        def body(self, limit=MAX_BODY):
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > limit:
                raise ValueError("missing or oversized request body")
            return self.rfile.read(length)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(os.path.join(HERE, "static", "index.html"), "rb") as f:
                    self.send_bytes(f.read(), "text/html; charset=utf-8")
            elif self.path == "/api/health":
                self.send_json(engine.health())
            else:
                self.send_bytes(b"not found", "text/plain", 404)

        def do_POST(self):
            try:
                if self.path == "/api/classify":
                    w, h = int(self.headers.get("X-Width", "0")), int(self.headers.get("X-Height", "0"))
                    rgb = self.body()
                    if w <= 0 or h <= 0 or len(rgb) != w * h * 3:
                        raise ValueError("body must be width*height*3 RGB bytes")
                    top = []
                    for label, prob in engine.classify(rgb, w, h):
                        top.append({"label": label, "prob": prob, "advice": advice.get(label, {})})
                    self.send_json({"top": top})
                elif self.path == "/api/transcribe":
                    self.send_json({"text": engine.transcribe(self.body(MAX_AUDIO_BYTES))})
                elif self.path == "/api/speak":
                    text = json.loads(self.body(10_000)).get("text", "").strip()
                    if not text or len(text) > MAX_TEXT:
                        raise ValueError("text must be 1-%d characters" % MAX_TEXT)
                    self.send_bytes(engine.speak(text), "audio/wav")
                else:
                    self.send_bytes(b"not found", "text/plain", 404)
            except ValueError as e:
                self.send_json({"error": str(e)}, 400)
            except Exception as e:  # keep the server alive
                print("error:", e, flush=True)
                self.send_json({"error": str(e)}, 500)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="target/release/libhie.so")
    ap.add_argument("--models", default="models")
    ap.add_argument("--advice", default=os.path.join(HERE, "advice.json"))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--crop-ms", default=None, help="crop model as a MindSpore Lite .ms file (needs the mindspore_lite package)")
    a = ap.parse_args()
    advice = json.load(open(a.advice, encoding="utf-8")) if os.path.exists(a.advice) else {}
    engine = Mock() if a.mock else Engine(a.lib, a.models, a.threads, a.crop_ms)
    print("models:", engine.health(), flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(engine, advice)).serve_forever()


if __name__ == "__main__":
    main()
